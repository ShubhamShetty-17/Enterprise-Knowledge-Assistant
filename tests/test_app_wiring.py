"""Static checks on app.py, because Streamlit itself is not importable in every test environment."""
import ast
from pathlib import Path

SOURCE = (Path(__file__).resolve().parent.parent / "app.py").read_text()


def test_app_parses_and_sets_page_config_before_anything_else_from_streamlit():
    ast.parse(SOURCE)
    assert SOURCE.index("st.set_page_config") < SOURCE.index("load_secrets_into_env(st.secrets)")


def test_secrets_are_loaded_before_the_project_modules_that_read_the_environment():
    assert SOURCE.index("load_secrets_into_env(st.secrets)") < SOURCE.index("from contextiq.agents.graph")


def test_demo_mode_hides_admin_upload_and_throttles():
    assert "and not DEMO" in SOURCE and "check_question_allowed" in SOURCE


def test_setup_runs_before_any_page_content():
    assert SOURCE.index("ensure_ready()\n") < SOURCE.index("# ---------------- chat")
