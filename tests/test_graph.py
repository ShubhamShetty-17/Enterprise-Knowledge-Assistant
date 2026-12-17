"""Conversation-flow tests. A scripted fake LLM replaces Gemini, so no API key is needed.

They check the plumbing (routing, memory, access, fallbacks), not the model's judgement.
"""
from types import SimpleNamespace

import pytest

from contextiq.access.policy import UserContext
from contextiq.agents import nodes
from contextiq.agents.edges import MAX_SEARCHES, route_after_grading, route_after_understanding
from contextiq.agents.graph import ask, build_graph
from contextiq.agents.nodes import split_citations
from contextiq.agents.prompts import fallback_message
from contextiq.utils.helpers import content_to_text

CUSTOMER = UserContext()
EMPLOYEE = UserContext(role="employee", department="sales", username="sneha")
DOC2 = {"content": "Annual leave is 24 days.", "source": "employee_handbook.docx",
        "page": None, "chunk_index": 1, "audience": "internal", "department": "all", "score": 0.2}
DOC = {"content": "Sales managers can approve 20 percent.", "source": "sales_playbook.docx",
       "page": None, "chunk_index": 0, "audience": "internal", "department": "sales", "score": 0.1}


class FakeLLM:
    """understand/coverage are lists consumed one per call; the last entry repeats."""

    def __init__(self, understand=None, coverage=None, text="Generated answer. (Source: sales_playbook.docx)"):
        self.understand_script = list(understand or [])
        self.coverage_script = list(coverage or [])
        self.text = text
        self.prompts = []

    @staticmethod
    def _next(script):
        return script.pop(0) if len(script) > 1 else script[0]

    def with_structured_output(self, schema):
        llm = self

        class Structured:
            def invoke(self, prompt):
                llm.prompts.append(prompt)
                item = llm._next(llm.understand_script if schema is nodes.Understanding else llm.coverage_script)
                if item is None:
                    return None
                return schema(**item) if isinstance(item, dict) else schema(coverage=item)

        return Structured()

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return SimpleNamespace(content=self.text)


@pytest.fixture
def setup(monkeypatch):
    calls = {"queries": [], "users": [], "ks": []}

    def install(llm, docs=(DOC,)):
        monkeypatch.setattr(nodes, "get_llm", lambda temperature=0.3, role="answer": llm)

        def fake_retrieve(query, k=4, vector_store=None, user=None):
            calls["queries"].append(query)
            calls["users"].append(user)
            calls["ks"].append(k)
            return list(docs)

        monkeypatch.setattr(nodes, "retrieve", fake_retrieve)
        return calls

    return install


KNOWLEDGE = {"intent": "knowledge", "standalone_query": "sales manager discount limit"}


def run(question="what discount can sales managers give?", user=EMPLOYEE, history=None, name="Sneha Pillai"):
    return ask(question, graph=build_graph(), user=user, history=history, user_name=name)


# ---------- pure routing ----------
def test_routing_after_understanding():
    assert route_after_understanding({"intent": "knowledge"}) == "retrieve"
    for intent in ("chitchat", "unclear", "off_topic"):
        assert route_after_understanding({"intent": intent}) == "end"


def test_routing_after_grading():
    assert route_after_grading({"coverage": "answers", "searches": 1}) == "generate"
    assert route_after_grading({"coverage": "partial", "searches": 1}) == "generate"
    assert route_after_grading({"coverage": "none", "searches": 1}) == "rewrite_query"
    assert route_after_grading({"coverage": "none", "searches": MAX_SEARCHES}) == "fallback"


def test_content_to_text():
    assert content_to_text([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]) == "ab"


# ---------- conversation behaviour ----------
def test_greeting_gets_a_reply_and_never_searches(setup):
    calls = setup(FakeLLM(understand=[{"intent": "chitchat", "reply": "Hello Sneha! I'm Zen."}]))
    out = run("hi")
    assert out["answer"] == "Hello Sneha! I'm Zen."
    assert out["answer_type"] == "chitchat"
    assert out["sources"] == [] and calls["queries"] == []


def test_empty_model_reply_gets_a_default_greeting(setup):
    setup(FakeLLM(understand=[{"intent": "chitchat", "reply": ""}]))
    out = run("hi")
    assert "Zen" in out["answer"] and "Sneha" in out["answer"]


def test_good_match_answers_with_sources(setup):
    calls = setup(FakeLLM(understand=[KNOWLEDGE], coverage=["answers"]))
    out = run()
    assert out["answer_type"] == "answer"
    assert out["sources"] == ["sales_playbook.docx"]
    assert "(Source" not in out["answer"] and out["answer"].startswith("Generated answer.")
    assert calls["queries"] == ["sales manager discount limit"]
    assert calls["ks"] == [5]


def test_partial_match_still_answers(setup):
    llm = FakeLLM(understand=[KNOWLEDGE], coverage=["partial"])
    setup(llm)
    out = run()
    assert out["answer_type"] == "partial" and out["sources"] == ["sales_playbook.docx"]
    assert "covers only part" in llm.prompts[-1]


def test_unparseable_grade_does_not_refuse(setup):
    setup(FakeLLM(understand=[KNOWLEDGE], coverage=[None]))
    assert run()["answer_type"] == "partial"


def test_unparseable_understanding_falls_back_to_search(setup):
    calls = setup(FakeLLM(understand=[None], coverage=["answers"]))
    out = run("what is the discount?")
    assert out["answer_type"] == "answer" and calls["queries"] == ["what is the discount?"]


def test_retry_after_a_miss_then_success(setup):
    calls = setup(FakeLLM(understand=[KNOWLEDGE], coverage=["none", "answers"]))
    out = run()
    assert out["answer_type"] == "answer" and out["searches"] == 2 and len(calls["queries"]) == 2
    assert calls["ks"] == [5, 10]          # the retry casts a wider net


def test_model_saying_no_answer_becomes_weak_match_without_sources(setup):
    setup(FakeLLM(understand=[KNOWLEDGE], coverage=["partial"], text="NO_ANSWER"))
    out = run()
    assert out["answer_type"] == "weak_match" and out["sources"] == [] and out["bailed_out"] is True
    assert "NO_ANSWER" not in out["answer"] and "couldn't find" in out["answer"]


def test_two_misses_with_documents_gives_weak_match(setup):
    setup(FakeLLM(understand=[KNOWLEDGE], coverage=["none"]))
    out = run()
    assert out["answer_type"] == "weak_match" and out["searches"] == MAX_SEARCHES
    assert "closest" not in out["answer"].lower() and "related material" not in out["answer"].lower()
    assert out["sources"] == []


def test_nothing_retrieved_gives_no_results(setup):
    setup(FakeLLM(understand=[KNOWLEDGE]), docs=())
    out = run()
    assert out["answer_type"] == "no_results"


def test_fallbacks_differ_and_never_hint_at_restricted_documents():
    msgs = {fallback_message("no_results", CUSTOMER), fallback_message("no_results", EMPLOYEE),
            fallback_message("weak_match", EMPLOYEE)}
    assert len(msgs) == 3
    for m in msgs:
        assert "restricted" not in m.lower() and "confidential" not in m.lower()
        assert "access to" not in m.lower()


def test_unclear_and_off_topic_are_handled(setup):
    setup(FakeLLM(understand=[{"intent": "unclear", "reply": "Which product do you mean?"}]))
    assert run("what about that?")["answer_type"] == "clarify"
    setup(FakeLLM(understand=[{"intent": "off_topic", "reply": "I can only help with Zenvora topics."}]))
    assert run("who won the cricket match?")["answer_type"] == "off_topic"


# ---------- memory and access ----------
def test_history_reaches_the_model(setup):
    llm = FakeLLM(understand=[KNOWLEDGE], coverage=["answers"])
    setup(llm)
    history = [{"role": "user", "content": "How many leave days do I get?"},
               {"role": "assistant", "content": "You get 24 days of annual leave."}]
    run("and sick leave?", history=history)
    assert "How many leave days do I get?" in llm.prompts[0]
    assert "24 days of annual leave" in llm.prompts[0]


def test_history_is_trimmed():
    long = [{"role": "user", "content": f"message {i} " + "x" * 2000} for i in range(20)]
    text = nodes._format_history(long)
    assert text.count("message") == nodes.HISTORY_MESSAGES
    assert len(text) < nodes.HISTORY_MESSAGES * (nodes.MAX_HISTORY_CHARS + 20)


def test_retrieval_uses_the_asking_users_permissions(setup):
    calls = setup(FakeLLM(understand=[KNOWLEDGE], coverage=["answers"]))
    run(user=EMPLOYEE)
    run(user=CUSTOMER)
    assert calls["users"] == [EMPLOYEE, CUSTOMER]


def test_customer_and_employee_get_different_personas(setup):
    llm = FakeLLM(understand=[{"intent": "chitchat", "reply": "hi"}])
    setup(llm)
    run("hi", user=CUSTOMER, name="")
    run("hi", user=EMPLOYEE, name="Sneha Pillai")
    assert "virtual assistant" in llm.prompts[0]
    assert "internal assistant" in llm.prompts[1] and "Sneha" in llm.prompts[1]


# ---------- citations, tone, source preference ----------
def test_split_citations_keeps_only_cited_files_and_cleans_text():
    docs = [DOC, DOC2]
    text, cited = split_citations("You get 24 days.\n\n(Source: employee_handbook.docx)", docs)
    assert cited == ["employee_handbook.docx"] and text == "You get 24 days."


def test_split_citations_handles_several_files_and_plural():
    text, cited = split_citations("Answer. (Sources: sales_playbook.docx, employee_handbook.docx)", [DOC, DOC2])
    assert cited == ["sales_playbook.docx", "employee_handbook.docx"] and text == "Answer."


def test_split_citations_ignores_unknown_names_and_falls_back_to_top_document():
    text, cited = split_citations("Answer. (Source: made_up.docx)", [DOC, DOC2])
    assert cited == ["sales_playbook.docx"]            # top-ranked retrieved document
    _, cited = split_citations("Answer with no citation.", [DOC, DOC2])
    assert cited == ["sales_playbook.docx"]


def test_split_citations_never_returns_an_empty_answer():
    text, _ = split_citations("(Source: sales_playbook.docx)", [DOC])
    assert text


def test_sources_shown_are_only_those_cited_not_everything_retrieved(setup):
    setup(FakeLLM(understand=[KNOWLEDGE], coverage=["answers"],
                  text="24 days. (Source: employee_handbook.docx)"), docs=(DOC, DOC2))
    assert run()["sources"] == ["employee_handbook.docx"]


def test_answers_are_told_not_to_greet(setup):
    llm = FakeLLM(understand=[KNOWLEDGE], coverage=["answers"])
    setup(llm)
    run()
    assert "Do not greet" in llm.prompts[-1]


def test_employees_are_told_to_prefer_internal_documents_customers_are_not(setup):
    llm = FakeLLM(understand=[KNOWLEDGE], coverage=["answers"])
    setup(llm)
    run(user=EMPLOYEE)
    employee_prompt = llm.prompts[-1]
    run(user=CUSTOMER, name="")
    customer_prompt = llm.prompts[-1]
    assert "Prefer internal documents" in employee_prompt
    assert "Prefer internal documents" not in customer_prompt


def test_employee_fallbacks_give_real_contacts_customer_fallback_gives_support():
    assert "hr@zenvora.example" in fallback_message("no_results", EMPLOYEE)
    assert "helpdesk@zenvora.example" in fallback_message("weak_match", EMPLOYEE)
    assert "support@zenvora.example" in fallback_message("weak_match", CUSTOMER)


def test_no_answer_is_not_trusted_when_the_grader_said_the_text_answers(setup):
    llm = FakeLLM(understand=[KNOWLEDGE], coverage=["answers"])
    replies = iter(["NO_ANSWER", "Sales managers can approve 20 percent. (Source: sales_playbook.docx)"])
    llm.invoke = lambda prompt: (llm.prompts.append(prompt) or SimpleNamespace(content=next(replies)))
    setup(llm)
    out = run()
    assert out["answer_type"] == "answer" and out["answer"].startswith("Sales managers")
    assert "NO_ANSWER" in llm.prompts[-2] and "NO_ANSWER" not in llm.prompts[-1]   # retried without the escape hatch
