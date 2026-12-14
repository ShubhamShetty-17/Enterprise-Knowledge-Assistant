import csv

import pytest

from contextiq import bootstrap as b


def make_dir(tmp_path, names=("a.docx", "b.docx"), missing_on_disk=()):
    with open(tmp_path / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "title", "audience", "department"])
        for n in names:
            w.writerow([n, n, "internal", "hr"])
            if n not in missing_on_disk:
                (tmp_path / n).write_text("x")
    return tmp_path


def test_demo_mode_flag():
    assert b.is_demo_mode({"CONTEXTIQ_DEMO": "1"}) and b.is_demo_mode({"CONTEXTIQ_DEMO": "True"})
    assert not b.is_demo_mode({}) and not b.is_demo_mode({"CONTEXTIQ_DEMO": "0"})


def test_secrets_fill_gaps_but_never_override_real_env():
    env = {"MODEL_NAME": "from-env"}
    copied = b.load_secrets_into_env({"GOOGLE_API_KEY": "k", "MODEL_NAME": "from-secrets", "OTHER": "x"}, env)
    assert env == {"MODEL_NAME": "from-env", "GOOGLE_API_KEY": "k"} and copied == ["GOOGLE_API_KEY"]


def test_demo_users_created_once_and_existing_skipped():
    existing = {"admin"}
    made = []

    def create(username, name, role, department, password):
        if username in existing:
            raise ValueError("exists")
        made.append((username, password))

    created = b.seed_demo_users(create, password="pw")
    assert "admin" not in created and "divya" in created and all(p == "pw" for _, p in made)


def test_pending_files_skip_indexed_and_files_missing_on_disk(tmp_path):
    d = make_dir(tmp_path, ("a.docx", "b.docx", "c.docx"), missing_on_disk=("c.docx",))
    assert [r["file_name"] for r in b.pending_company_files(d, ["a.docx"])] == ["b.docx"]
    assert b.pending_company_files(d, ["a.docx", "b.docx"]) == []


def test_seed_indexes_only_missing_with_their_tags_and_reports_progress(tmp_path):
    d = make_dir(tmp_path)
    calls, progress, pauses = [], [], []

    def ingest(path, **kw):
        calls.append((path.split("/")[-1], kw["audience"], kw["department"]))
        return 10

    total = b.seed_company_data(d, ["a.docx"], ingest, on_file=lambda *a: progress.append(a), sleep=pauses.append)
    assert calls == [("b.docx", "internal", "hr")] and total == 10 and progress == [("b.docx", 1, 1)]
    assert pauses == []        # no pause needed after the last file


def test_seed_does_nothing_when_everything_is_indexed(tmp_path):
    d = make_dir(tmp_path)
    assert b.seed_company_data(d, ["a.docx", "b.docx"], lambda *a, **k: pytest.fail("should not ingest")) == 0


def test_demo_throttle():
    assert b.check_question_allowed(999, 0, 100, demo=False) is None
    assert b.check_question_allowed(b.DEMO_MAX_QUESTIONS, 0, 100, demo=True) is not None
    assert b.check_question_allowed(1, 99.0, 100.0, demo=True) is not None     # too fast
    assert b.check_question_allowed(1, 90.0, 100.0, demo=True) is None


def test_stale_files_are_those_not_in_the_manifest(tmp_path):
    d = make_dir(tmp_path)
    assert b.stale_files(["a.docx", "my_notes.pdf", "b.docx"], d) == ["my_notes.pdf"]
