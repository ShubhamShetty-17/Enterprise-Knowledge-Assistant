"""Access-control tests. They use fake embeddings, so they need no API key or network."""
import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from contextiq.access.policy import UserContext, build_filter, is_allowed
from contextiq.retrieval.retriever import retrieve

DOCS = [  # (file name, audience, department)
    ("pricing.docx", "public", "all"),
    ("handbook.docx", "internal", "all"),
    ("runbook.docx", "internal", "engineering"),
    ("sales_playbook.docx", "internal", "sales"),
    ("compensation.docx", "internal", "hr"),
]

CUSTOMER = UserContext()
ENG = UserContext(role="employee", department="engineering", username="eng")
SALES = UserContext(role="employee", department="sales", username="sales")
HR = UserContext(role="hr", department="hr", username="hr")
ADMIN = UserContext(role="admin", username="admin")
UNKNOWN_ROLE = UserContext(role="superuser")


@pytest.fixture
def store(tmp_path):
    s = Chroma(
        collection_name="access_test",
        persist_directory=str(tmp_path / "db"),
        embedding_function=DeterministicFakeEmbedding(size=32),
    )
    docs = [
        Document(
            page_content=f"content of {name}",
            metadata={"file_name": name, "audience": a, "department": d},
        )
        for name, a, d in DOCS
    ]
    # a chunk indexed without any tags must be invisible to everyone but admins
    docs.append(Document(page_content="untagged chunk", metadata={"file_name": "untagged.docx"}))
    s.add_documents(docs)
    return s


def visible(store, user):
    return {r["source"] for r in retrieve("anything", k=20, vector_store=store, user=user)}


def test_default_filter_is_public_only():
    assert build_filter(None) == {"audience": "public"}
    assert build_filter(UNKNOWN_ROLE) == {"audience": "public"}
    assert build_filter(ADMIN) is None


def test_customer_sees_only_public(store):
    assert visible(store, CUSTOMER) == {"pricing.docx"}


def test_no_user_means_customer(store):
    assert visible(store, None) == {"pricing.docx"}


def test_unknown_role_gets_least_privilege(store):
    assert visible(store, UNKNOWN_ROLE) == {"pricing.docx"}


def test_employee_sees_public_general_and_own_department(store):
    assert visible(store, ENG) == {"pricing.docx", "handbook.docx", "runbook.docx"}
    assert visible(store, SALES) == {"pricing.docx", "handbook.docx", "sales_playbook.docx"}


def test_hr_sees_hr_documents(store):
    assert visible(store, HR) == {"pricing.docx", "handbook.docx", "compensation.docx"}


def test_employee_cannot_see_hr_confidential(store):
    assert "compensation.docx" not in visible(store, ENG)
    assert "compensation.docx" not in visible(store, SALES)


def test_admin_sees_everything_including_untagged(store):
    assert visible(store, ADMIN) == {n for n, _, _ in DOCS} | {"untagged.docx"}


def test_untagged_chunks_hidden_from_non_admins(store):
    for user in (CUSTOMER, ENG, HR, UNKNOWN_ROLE):
        assert "untagged.docx" not in visible(store, user)


def test_customer_salary_question_leaks_nothing(store):
    results = retrieve("What are the salary bands for L5 managers?", k=20, vector_store=store, user=CUSTOMER)
    assert all(r["audience"] == "public" for r in results)


@pytest.mark.parametrize("user", [CUSTOMER, ENG, SALES, HR, ADMIN, UNKNOWN_ROLE])
def test_filter_matches_plain_python_policy(store, user):
    expected = {n for n, a, d in DOCS if is_allowed(user, a, d)}
    got = visible(store, user) - {"untagged.docx"}
    assert got == expected
