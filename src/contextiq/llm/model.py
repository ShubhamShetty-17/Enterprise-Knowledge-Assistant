import logging
import os

from langchain_google_genai import ChatGoogleGenerativeAI

from contextiq.config.settings import GOOGLE_API_KEY, MODEL_NAME
from contextiq.llm.routing import RoutedLLM

logger = logging.getLogger("contextiq.llm")

# Short, structured steps go to Groq first; the answer goes to Gemini first unless ANSWER_PROVIDER=groq.
# Each falls back to the other provider, and everything stays on Gemini if Groq is not set up.
LIGHT_ROLES = {"understand", "grade", "rewrite"}
GEMINI_TIMEOUT_SECONDS = 20   # a call that hangs longer than this fails, so the other provider can take over
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"   # check Groq's models page; override with GROQ_MODEL


def _gemini(temperature: float, max_retries: int):
    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=GOOGLE_API_KEY,
        temperature=temperature,
        max_retries=max_retries,
        timeout=GEMINI_TIMEOUT_SECONDS,
    )


def _groq(temperature: float):
    """Return a Groq chat model, or None when it is not configured or not installed."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        return None
    try:
        from langchain_groq import ChatGroq
    except ImportError:
        logger.warning("GROQ_API_KEY is set but langchain-groq is not installed; using Gemini only.")
        return None
    name = os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL
    base = dict(model=name, api_key=key, temperature=temperature, max_retries=1, timeout=30)
    attempts = []
    if name.startswith("openai/gpt-oss"):
        # Reasoning models think before answering; a low effort keeps these short steps fast.
        attempts.append({**base, "reasoning_effort": os.getenv("GROQ_REASONING_EFFORT") or "low"})
    attempts.append(base)
    for kwargs in attempts:
        try:
            return ChatGroq(**kwargs)
        except Exception as error:      # a client that cannot be built must never take the app down
            logger.warning("Could not create the Groq client (%s: %s)", type(error).__name__, str(error)[:150])
    return None


def _groq_structured_options() -> dict:
    """gpt-oss follows a JSON schema more reliably than it follows a tool call."""
    if (os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL).startswith("openai/gpt-oss"):
        return {"method": "json_schema"}
    return {}


def answer_provider() -> str:
    """Which provider tries the answer step first: "gemini" (default) or "groq" (ANSWER_PROVIDER)."""
    return "groq" if (os.getenv("ANSWER_PROVIDER") or "").strip().lower() == "groq" else "gemini"


def get_llm(temperature: float = 0.3, role: str = "answer"):
    """Chat model for one step of the graph. `role` is understand, grade, rewrite or answer."""
    groq = _groq(temperature)
    if groq is None:
        return _gemini(temperature, max_retries=2)
    if role in LIGHT_ROLES or answer_provider() == "groq":
        gemini = _gemini(temperature, max_retries=1)       # fallback side: one retry is fine
        return RoutedLLM(groq, gemini, "groq", "gemini", primary_structured=_groq_structured_options())
    gemini = _gemini(temperature, max_retries=0)           # main side: fail over at once, no hidden waiting
    return RoutedLLM(gemini, groq, "gemini", "groq", fallback_structured=_groq_structured_options())
