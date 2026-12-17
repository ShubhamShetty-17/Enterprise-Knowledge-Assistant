import logging
import os
import sys
import threading
import time
from pathlib import Path

# Streamlit Community Cloud ships an old SQLite that ChromaDB rejects; use the bundled one if present.
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)                      # data/chroma_db is a relative path
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Zenvora ContextIQ", page_icon="🧠", layout="wide")

from contextiq.bootstrap import (  # noqa: E402
    check_question_allowed, demo_password, is_demo_mode, load_secrets_into_env, seed_company_data,
    seed_demo_users, DEMO_USERS, pending_company_files,
)

try:                                # hosted deployments keep keys in Streamlit secrets, not .env
    load_secrets_into_env(st.secrets)
except Exception:                   # no secrets file when running locally
    pass

from contextiq.access.policy import AUDIENCES, DEPARTMENTS, UserContext  # noqa: E402
from contextiq.agents.graph import ask, build_graph  # noqa: E402
from contextiq.agents.prompts import ASSISTANT_NAME, first_name  # noqa: E402
from contextiq.auth.users import authenticate, create_user  # noqa: E402
from contextiq.ingestion.pipeline import ingest_file, list_indexed_files  # noqa: E402

DEMO = is_demo_mode()
COMPANY_DIR = ROOT / "data" / "company"
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_MB = 10
MAX_QUESTION_CHARS = 1000
MAX_FAILED_LOGINS = 5
LOCKOUT_SECONDS = 60

RATE_LIMIT_MESSAGE = "I'm getting a lot of requests right now. Please try again in about a minute."
GENERIC_ERROR_MESSAGE = "Sorry, something went wrong on my side. Please try again."
logger = logging.getLogger("contextiq")


def is_rate_limit(error: Exception) -> bool:
    """True for "too many requests" and for "the model is overloaded" (503) errors."""
    text = str(error)
    return ("429" in text or "503" in text or "RESOURCE_EXHAUSTED" in text or "UNAVAILABLE" in text
            or "high demand" in text or "quota" in text.lower())


@st.cache_resource
def get_graph():
    return build_graph()


ss = st.session_state
ss.setdefault("auth", None)          # {"user": UserContext, "name": str} once signed in
ss.setdefault("failed_logins", 0)
ss.setdefault("locked_until", 0.0)
ss.setdefault("chats", {"customer": [], "employee": []})
ss.setdefault("asked", 0)
ss.setdefault("last_asked_at", 0.0)


# ---------------- first-start setup ----------------
@st.cache_resource
def _setup_lock() -> threading.Lock:
    return threading.Lock()


def ensure_ready() -> None:
    """Build the demo accounts and the document index on a fresh server (both are git-ignored)."""
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("GOOGLE_API_KEY is not set. Add it to `.env` locally, or to the app's Secrets when hosted.")
        st.stop()
    if ss.get("ready"):
        return
    with _setup_lock():                       # one visitor builds it, the others wait
        seed_demo_users(create_user)
        if pending_company_files(COMPANY_DIR, list_indexed_files()):
            with st.status("Setting up the Zenvora knowledge base. The first start takes a minute or two...",
                           expanded=True) as status:
                try:
                    seed_company_data(
                        COMPANY_DIR, list_indexed_files(), ingest_file,
                        on_file=lambda name, i, n: status.write(f"Indexed {name} ({i}/{n})"),
                    )
                    status.update(label="Knowledge base ready", state="complete", expanded=False)
                except Exception as error:
                    logger.exception("First-start indexing failed")
                    status.update(label="Setup did not finish", state="error")
                    st.error("Indexing stopped (probably the free API quota). Wait a minute and refresh the page; "
                             "it continues where it stopped.")
                    st.stop()
    ss.ready = True


ensure_ready()


# ---------------- chat ----------------
def new_conversation_button(chat_key: str) -> None:
    if st.sidebar.button("New conversation", use_container_width=True, key=f"new_{chat_key}"):
        ss.chats[chat_key] = []
        st.rerun()


def render_chat(chat_key: str, user: UserContext, placeholder: str, user_name: str = "") -> None:
    history = ss.chats[chat_key]

    if not history:  # welcome message, shown but not stored as conversation history
        hello = f"Hi {first_name(user_name)}!" if user_name else "Hi there!"
        with st.chat_message("assistant"):
            st.markdown(f"{hello} I'm {ASSISTANT_NAME}. What would you like to know?")

    for m in history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                st.caption("Sources: " + ", ".join(m["sources"]))

    question = st.chat_input(placeholder)
    if not question:
        return
    if len(question) > MAX_QUESTION_CHARS:
        st.warning(f"Please keep questions under {MAX_QUESTION_CHARS} characters.")
        return
    slow_down = check_question_allowed(ss.asked, ss.last_asked_at, time.time(), DEMO)
    if slow_down:
        st.warning(slow_down)
        return
    ss.asked += 1
    ss.last_asked_at = time.time()

    # Earlier turns give the assistant its memory; failed turns are left out.
    earlier = [
        {"role": m["role"], "content": m["content"]}
        for m in history
        if m.get("type") != "error"
    ]
    history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                out = ask(question, graph=get_graph(), user=user, history=earlier, user_name=user_name)
                answer, sources, answer_type = out["answer"], out["sources"], out["answer_type"]
            except Exception as e:
                logger.exception("Answering failed")   # details go to the server log, not the user
                answer = RATE_LIMIT_MESSAGE if is_rate_limit(e) else GENERIC_ERROR_MESSAGE
                sources, answer_type = [], "error"
        st.markdown(answer)
        if answer_type == "partial":
            st.caption("This answer covers only part of your question.")
        if sources:
            st.caption("Sources: " + ", ".join(sources))

    history.append({"role": "assistant", "content": answer, "sources": sources, "type": answer_type})


# ---------------- employee portal ----------------
def login_form() -> None:
    st.subheader("Employee sign in")
    remaining = ss.locked_until - time.time()
    if remaining > 0:
        st.error(f"Too many failed attempts. Try again in {int(remaining) + 1} seconds.")
        return

    if DEMO:
        st.info("Demo accounts (all fictional): " + ", ".join(f"`{u[0]}` ({u[2]}{', ' + u[3] if u[3] else ''})" for u in DEMO_USERS)
                + f". Password: `{demo_password()}`")
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")

    if submitted:
        result = authenticate(username, password)
        if result:
            ss.auth, ss.failed_logins = result, 0
            st.rerun()
        ss.failed_logins += 1
        if ss.failed_logins >= MAX_FAILED_LOGINS:
            ss.locked_until, ss.failed_logins = time.time() + LOCKOUT_SECONDS, 0
        st.error("Incorrect username or password.")


def admin_upload_panel() -> None:
    with st.sidebar.expander("Admin: add documents"):
        audience = st.selectbox("Audience", AUDIENCES, index=1)
        if audience == "public":
            department = "all"
            st.caption("Public documents are visible to everyone (department: all).")
        else:
            department = st.selectbox("Department", DEPARTMENTS)
        files = st.file_uploader("PDF or DOCX", type=["pdf", "docx"], accept_multiple_files=True)

        if st.button("Index files", disabled=not files, use_container_width=True):
            for up in files:
                if up.size > MAX_UPLOAD_MB * 1024 * 1024:
                    st.error(f"{up.name}: larger than {MAX_UPLOAD_MB} MB")
                    continue
                path = RAW_DIR / Path(up.name).name       # drop any directory part of the name
                path.write_bytes(up.getbuffer())
                bar = st.progress(0.0, text=f"Indexing {up.name}...")
                try:
                    added = ingest_file(
                        str(path),
                        audience=audience,
                        department=department,
                        chunk_size=500,
                        chunk_overlap=80,
                        on_progress=lambda done, total, bar=bar, name=up.name: bar.progress(
                            done / total, text=f"{name}: {done}/{total} chunks"
                        ),
                    )
                    bar.empty()
                    st.success(f"{up.name}: {added} chunks indexed" if added else f"{up.name}: already indexed")
                except Exception as e:
                    bar.empty()
                    st.error(f"{up.name}: {e}")


def employee_portal() -> None:
    if not ss.auth:
        login_form()
        return

    user: UserContext = ss.auth["user"]
    with st.sidebar:
        st.success(f"Signed in as {ss.auth['name']}")
        st.caption(f"Role: {user.role}" + (f" · Department: {user.department}" if user.department else ""))
        if st.button("Sign out", use_container_width=True):
            ss.auth = None
            ss.chats["employee"] = []
            st.rerun()

        st.subheader("Documents you can access")
        files = list_indexed_files(for_user=user)
        for name in files or []:
            st.write(f"• {name}")
        if not files:
            st.caption("Nothing indexed yet.")

    if user.role == "admin" and not DEMO:      # a public demo must not let visitors change the shared index
        admin_upload_panel()

    st.title("Employee knowledge assistant")
    st.caption("Ask about policies, benefits, onboarding and your department's documents.")
    new_conversation_button("employee")
    render_chat("employee", user, "Ask about company policies", user_name=ss.auth["name"])


# ---------------- main ----------------
with st.sidebar:
    st.title("Zenvora ContextIQ")
    mode = st.radio("Mode", ["Customer assistant", "Employee portal"])

if mode == "Customer assistant":
    st.title("Zenvora customer assistant")
    st.caption("Ask about Zenvora products, pricing and support. For account-specific help, email support@zenvora.example.")
    new_conversation_button("customer")
    render_chat("customer", UserContext(), "Ask about Zenvora products")
else:
    employee_portal()
