"""Start-up helpers for a fresh deployment (for example Streamlit Community Cloud).

A new server has no vector index and no user accounts, because both are generated
files that are deliberately kept out of git. These helpers build them on first start.
Nothing here imports Streamlit, so it can be tested on its own.
"""
import csv
import os
import time
from pathlib import Path
from typing import Callable, Mapping

SECONDS_PER_CHUNK = 0.8        # paces indexing under the free-tier embedding limit
DEMO_MAX_QUESTIONS = 40        # per browser session, protects the owner's API quota
DEMO_MIN_SECONDS_BETWEEN = 3.0

DEMO_USERS = [  # (username, display name, role, department)
    ("admin", "Admin", "admin", ""),
    ("divya", "Divya Sharma (HR)", "hr", "hr"),
    ("kavya", "Kavya Patil (Engineering)", "employee", "engineering"),
    ("sneha", "Sneha Pillai (Sales)", "employee", "sales"),
    ("pooja", "Pooja Nambiar (IT)", "employee", "it"),
]
DEFAULT_DEMO_PASSWORD = "Zenvora@2026"

SECRET_KEYS = ("GOOGLE_API_KEY", "MODEL_NAME", "GROQ_API_KEY", "GROQ_MODEL", "GROQ_REASONING_EFFORT", "ANSWER_PROVIDER", "CONTEXTIQ_DEMO", "CONTEXTIQ_DEMO_PASSWORD")


def is_demo_mode(env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    return str(env.get("CONTEXTIQ_DEMO", "")).strip().lower() in ("1", "true", "yes", "on")


def demo_password(env: Mapping[str, str] | None = None) -> str:
    env = os.environ if env is None else env
    return env.get("CONTEXTIQ_DEMO_PASSWORD") or DEFAULT_DEMO_PASSWORD


def load_secrets_into_env(secrets: Mapping, env: dict | None = None) -> list[str]:
    """Copy known keys from a secrets mapping (st.secrets) into the environment.

    Real environment variables win, so local `.env` / shell settings are never overridden.
    Returns the names that were set.
    """
    env = os.environ if env is None else env
    copied = []
    for key in SECRET_KEYS:
        if key in secrets and not env.get(key):
            env[key] = str(secrets[key])
            copied.append(key)
    return copied


def seed_demo_users(create_user: Callable, password: str | None = None) -> list[str]:
    """Create any missing demo accounts. Returns the usernames created."""
    password = password or demo_password()
    created = []
    for username, name, role, department in DEMO_USERS:
        try:
            create_user(username, name, role, department, password)
            created.append(username)
        except ValueError:      # already exists
            pass
    return created


def read_manifest(company_dir: Path) -> list[dict]:
    with open(Path(company_dir) / "manifest.csv", newline="") as f:
        return list(csv.DictReader(f))


def pending_company_files(company_dir: Path, indexed: list[str]) -> list[dict]:
    """Manifest rows whose file is not indexed yet (and exists on disk)."""
    done = set(indexed)
    return [r for r in read_manifest(company_dir)
            if r["file_name"] not in done and (Path(company_dir) / r["file_name"]).exists()]


def seed_company_data(company_dir: Path, indexed: list[str], ingest: Callable,
                      on_file: Callable[[str, int, int], None] | None = None,
                      sleep: Callable[[float], None] = time.sleep) -> int:
    """Index every company document that is missing. Returns the number of chunks added."""
    pending = pending_company_files(company_dir, indexed)
    total_chunks = 0
    for i, row in enumerate(pending, 1):
        began = time.monotonic()
        added = ingest(str(Path(company_dir) / row["file_name"]), audience=row["audience"],
                       department=row["department"], chunk_size=500, chunk_overlap=80)
        total_chunks += added or 0
        if on_file:
            on_file(row["file_name"], i, len(pending))
        pause = (added or 0) * SECONDS_PER_CHUNK - (time.monotonic() - began)
        if pause > 0 and i < len(pending):
            sleep(pause)
    return total_chunks


def check_question_allowed(asked: int, last_asked_at: float, now: float, demo: bool) -> str | None:
    """Return a message when a public-demo visitor should be slowed down, else None."""
    if not demo:
        return None
    if asked >= DEMO_MAX_QUESTIONS:
        return (f"This demo allows {DEMO_MAX_QUESTIONS} questions per session to protect its free "
                "API quota. Refresh the page to start a new session.")
    if now - last_asked_at < DEMO_MIN_SECONDS_BETWEEN:
        return "Please wait a few seconds between questions."
    return None


def stale_files(indexed: list[str], company_dir: Path) -> list[str]:
    """Indexed files that are not part of the shipped company data (for example test uploads)."""
    keep = {r["file_name"] for r in read_manifest(company_dir)}
    return [name for name in indexed if name not in keep]
