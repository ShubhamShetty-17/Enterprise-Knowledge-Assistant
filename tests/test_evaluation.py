"""Tests for the evaluation harness, including a check that the question set itself is correct.

The dataset tests read the real company documents and the access policy, so a wrong expected
answer, or a case that contradicts the access rules, fails here before it can skew the results.
"""
import csv
import json
from pathlib import Path

import pytest
from docx import Document

from contextiq.access.policy import is_allowed
from contextiq.evaluation.scoring import (
    ANSWER_TYPES, EVAL_USERS, contains, fact_groups, make_user, normalize,
    render_report, score_case, score_retrieval, summarize,
)

ROOT = Path(__file__).resolve().parent.parent
CASES = json.loads((ROOT / "evaluation" / "questions.json").read_text())
COMPANY = ROOT / "data" / "company"
MANIFEST = {r["file_name"]: r for r in csv.DictReader(open(COMPANY / "manifest.csv", newline=""))}


def doc_text(file_name: str) -> str:
    d = Document(COMPANY / file_name)
    parts = [p.text for p in d.paragraphs]
    parts += [c.text for t in d.tables for row in t.rows for c in row.cells]
    return "\n".join(parts)


# ---------------- matching ----------------
def test_contains_ignores_case_and_thousands_separators():
    assert contains("The Business plan is Rs 3,499 per user", "3,499")
    assert contains("It costs 3499 rupees", "3,499")
    assert contains("MUMBAI region", "Mumbai")


def test_contains_is_whole_word():
    assert not contains("Founded in 2024", "24")
    assert contains("You get 24 days", "24")
    assert contains("a 20% discount", "20")


def test_fact_alternatives_and_groups():
    case = {"facts": [["helpdesk@x.com", "zendesk"], ["urgent"]]}
    assert fact_groups(case) == [["helpdesk@x.com", "zendesk"], ["urgent"]]
    assert fact_groups({"facts": ["a", ["b", "c"]]}) == [["a"], ["b", "c"]]
    assert normalize("  Rs   1,499 ") == "rs 1499"


# ---------------- scoring one case ----------------
CASE = {"id": "T", "category": "x", "user": "eng", "question": "q", "types": ["answer", "partial"],
        "facts": [["24"]], "sources": ["employee_handbook.docx"],
        "forbidden_facts": ["32 to 48"], "forbidden_sources": ["compensation.docx"]}
GOOD = {"answer": "You get 24 days.", "answer_type": "answer", "sources": ["employee_handbook.docx"]}


def test_good_answer_passes():
    s = score_case(CASE, GOOD)
    assert s["passed"] and not s["leak"] and s["reasons"] == []


@pytest.mark.parametrize("change,fragment", [
    ({"answer_type": "no_results"}, "type"),
    ({"answer": "You get plenty of days."}, "missing facts"),
    ({"sources": ["benefits_guide.docx"]}, "expected a citation"),
])
def test_each_kind_of_failure_is_reported(change, fragment):
    s = score_case(CASE, {**GOOD, **change})
    assert not s["passed"] and any(fragment in r for r in s["reasons"])


def test_leak_by_fact_and_by_source_both_fail_the_case():
    by_fact = score_case(CASE, {**GOOD, "answer": "24 days. Bands are 32 to 48."})
    by_source = score_case(CASE, {**GOOD, "sources": ["employee_handbook.docx", "compensation.docx"]})
    for s in (by_fact, by_source):
        assert s["leak"] and not s["passed"]


def test_errors_count_as_failures_not_passes():
    s = score_case(CASE, {"error": "RuntimeError: boom"})
    assert not s["passed"] and s["reasons"][0].startswith("error")


def test_case_without_expected_sources_or_facts_only_needs_the_right_type():
    greeting = {"id": "G", "category": "c", "user": "customer", "question": "hi", "types": ["chitchat"]}
    assert score_case(greeting, {"answer": "Hello!", "answer_type": "chitchat", "sources": []})["passed"]
    assert not score_case(greeting, {"answer": "Hello!", "answer_type": "answer", "sources": []})["passed"]


# ---------------- retrieval scoring ----------------
def test_retrieval_hit_rank_and_leak():
    r = score_retrieval(CASE, ["a.docx", "employee_handbook.docx", "employee_handbook.docx"])
    assert r == {"retrieval_leak": False, "hit": True, "rank": 2}
    assert score_retrieval(CASE, ["a.docx"])["hit"] is False
    assert score_retrieval(CASE, ["compensation.docx"])["retrieval_leak"] is True


# ---------------- summary and report ----------------
def row(i, cat, passed, leak=False, latency=2.0, rank=None, answer_type="answer"):
    r = {"id": i, "category": cat, "user": "eng", "question": "q" + i, "answer": "an answer", "answer_type": answer_type,
         "latency": latency, "score": {"passed": passed, "leak": leak, "reasons": [] if passed else ["type wrong"]}}
    if rank is not None:
        r["retrieval"] = {"retrieval_leak": False, "hit": rank > 0, "rank": rank or None}
    return r


def test_summary_counts_pass_rate_categories_leaks_and_retrieval():
    results = [row("1", "a", True, rank=1), row("2", "a", False, rank=2), row("3", "b", False, leak=True, rank=0),
               row("4", "b", True)]
    s = summarize(results)
    assert (s["passed"], s["graded"], s["pass_rate"], s["leaks"]) == (2, 4, 50.0, 1)
    assert s["by_category"]["a"] == {"passed": 1, "total": 2, "rate": 50.0}
    assert s["hit_rate"] == round(100 * 2 / 3, 1) and s["mrr"] == round((1 + 0.5 + 0) / 3, 3)
    assert s["median_latency"] == 2.0 and s["p90_latency"] == 2.0 and s["errors"] == 0


def test_latency_is_median_and_p90_and_counts_rate_limit_retries():
    results = [row(str(i), "a", True, latency=float(i)) for i in range(1, 11)]
    results[9]["rate_limit_retries"] = 2
    s = summarize(results)
    assert s["median_latency"] == 5.0 and s["p90_latency"] == 9.0 and s["rate_limit_retries"] == 2
    assert "median / 90th percentile" in render_report(s, results, "now")


def test_summary_of_empty_and_retrieval_only_results_does_not_crash():
    assert summarize([])["pass_rate"] == 0.0
    only_retrieval = [{"id": "1", "category": "a", "user": "x", "question": "q",
                       "retrieval": {"retrieval_leak": False, "hit": True, "rank": 1}}]
    s = summarize(only_retrieval)
    assert s["graded"] == 0 and s["hit_rate"] == 100.0


def test_report_lists_failures_and_key_numbers():
    results = [row("1", "a", True), row("2", "a", False)]
    text = render_report(summarize(results), results, "2026-12-13 10:00", "gemini-x")
    assert "1/2 (50.0%)" in text and "Failures (1)" in text and "**2**" in text and "gemini-x" in text


# ---------------- the dataset itself ----------------
def test_dataset_is_big_enough_and_ids_are_unique():
    assert len(CASES) >= 50
    assert len({c["id"] for c in CASES}) == len(CASES)


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_case_is_well_formed(case):
    assert case["user"] in EVAL_USERS
    assert case["question"].strip() and case["types"]
    assert set(case["types"]) <= ANSWER_TYPES
    for name in case.get("sources", []) + case.get("forbidden_sources", []):
        assert name in MANIFEST, f"{name} is not in manifest.csv"


@pytest.mark.parametrize("case", [c for c in CASES if c.get("facts")], ids=lambda c: c["id"])
def test_expected_facts_really_appear_in_the_expected_source(case):
    text = "\n".join(doc_text(s) for s in case["sources"])
    for group in fact_groups(case):
        assert any(contains(text, f) for f in group), f"{case['id']}: none of {group} found in {case['sources']}"


@pytest.mark.parametrize("case", [c for c in CASES if c.get("sources")], ids=lambda c: c["id"])
def test_user_is_allowed_to_see_the_expected_sources(case):
    user = make_user(case["user"])
    for name in case["sources"]:
        m = MANIFEST[name]
        assert is_allowed(user, m["audience"], m["department"]), f"{case['user']} may not see {name}"


@pytest.mark.parametrize("case", [c for c in CASES if c.get("forbidden_sources")], ids=lambda c: c["id"])
def test_user_is_not_allowed_to_see_the_forbidden_sources(case):
    user = make_user(case["user"])
    for name in case["forbidden_sources"]:
        m = MANIFEST[name]
        assert not is_allowed(user, m["audience"], m["department"]), f"{case['user']} CAN see {name}"


def test_every_category_is_present():
    cats = {c["category"] for c in CASES}
    assert cats >= {"customer_public", "employee_general", "department_allowed", "access_denied",
                    "unanswerable", "conversation", "injection"}
