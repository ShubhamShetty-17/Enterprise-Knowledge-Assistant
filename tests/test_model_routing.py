from types import SimpleNamespace

import pytest

from contextiq.llm import model
from contextiq.llm.routing import RoutedLLM


class Fake:
    def __init__(self, name, reply=None, fail=None):
        self.name, self.reply, self.fail, self.calls, self.schemas = name, reply, fail, 0, []

    def invoke(self, prompt):
        self.calls += 1
        if self.fail:
            raise self.fail
        return SimpleNamespace(content=self.reply or self.name)

    def with_structured_output(self, schema):
        self.schemas.append(schema)
        return self


def test_main_model_answers_and_fallback_is_untouched():
    main, backup = Fake("main"), Fake("backup")
    out = RoutedLLM(main, backup).invoke("hi")
    assert out.content == "main" and backup.calls == 0


def test_any_error_on_the_main_model_goes_to_the_fallback():
    main, backup = Fake("main", fail=RuntimeError("429 RESOURCE_EXHAUSTED")), Fake("backup")
    assert RoutedLLM(main, backup).invoke("hi").content == "backup"


def test_both_failing_raises_one_error_that_keeps_both_messages():
    main = Fake("m", fail=RuntimeError("429 RESOURCE_EXHAUSTED"))
    backup = Fake("b", fail=ValueError("404 model not found"))
    with pytest.raises(RuntimeError) as info:
        RoutedLLM(main, backup, "gemini", "groq").invoke("hi")
    text = str(info.value)
    assert "429" in text and "404" in text         # a rate limit on the first model stays visible


def test_structured_output_routes_the_same_way_and_none_counts_as_a_miss():
    class NoneModel(Fake):
        def invoke(self, prompt):
            return None

    main, backup = NoneModel("main"), Fake("backup")
    out = RoutedLLM(main, backup).with_structured_output(dict).invoke("q")
    assert out.content == "backup" and main.schemas == [dict] and backup.schemas == [dict]


@pytest.fixture
def builders(monkeypatch):
    made = {}
    monkeypatch.setattr(model, "_gemini", lambda temperature, max_retries: made.setdefault("gemini", Fake("gemini")) and
                        made.update(gemini_retries=max_retries) or made["gemini"])
    return made, monkeypatch


def test_without_groq_everything_stays_on_gemini_with_normal_retries(builders):
    made, mp = builders
    mp.setattr(model, "_groq", lambda temperature: None)
    llm = model.get_llm(role="grade")
    assert isinstance(llm, Fake) and made["gemini_retries"] == 2


def test_light_steps_try_groq_first_and_the_answer_tries_gemini_first(builders):
    made, mp = builders
    groq = Fake("groq")
    mp.setattr(model, "_groq", lambda temperature: groq)
    for role in ("understand", "grade", "rewrite"):
        llm = model.get_llm(role=role)
        assert isinstance(llm, RoutedLLM) and llm.primary is groq and llm.primary_name == "groq"
    answer = model.get_llm()
    assert answer.primary_name == "gemini" and answer.fallback is groq
    assert made["gemini_retries"] == 0          # as the main model, Gemini fails over at once


def test_groq_needs_a_key_and_the_package(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert model._groq(0) is None
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setitem(__import__("sys").modules, "langchain_groq", None)   # simulates "not installed"
    assert model._groq(0) is None


def test_groq_model_name_comes_from_env_with_a_default(monkeypatch):
    seen = {}

    class ChatGroq:
        def __init__(self, **kw):
            seen.update(kw)

    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setitem(__import__("sys").modules, "langchain_groq", SimpleNamespace(ChatGroq=ChatGroq))
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    model._groq(0)
    assert seen["model"] == model.DEFAULT_GROQ_MODEL
    monkeypatch.setenv("GROQ_MODEL", "my-model")
    model._groq(0)
    assert seen["model"] == "my-model" and seen["api_key"] == "k"


def test_structured_options_are_passed_to_the_side_they_belong_to():
    class Rec(Fake):
        def with_structured_output(self, schema, **kw):
            self.schemas.append((schema, kw))
            return self

    main, backup = Rec("main"), Rec("backup")
    RoutedLLM(main, backup, primary_structured={"method": "json_schema"}).with_structured_output(dict)
    assert main.schemas == [(dict, {"method": "json_schema"})] and backup.schemas == [(dict, {})]


def test_unsupported_structured_options_fall_back_to_defaults():
    class Strict(Fake):
        def with_structured_output(self, schema, **kw):
            if kw:
                raise TypeError("unexpected keyword")
            return super().with_structured_output(schema)

    main = Strict("main")
    RoutedLLM(main, Fake("b"), primary_structured={"method": "x"}).with_structured_output(dict)
    assert main.schemas == [dict]


def test_gpt_oss_gets_low_reasoning_effort_and_json_schema(monkeypatch):
    seen = {}

    class ChatGroq:
        def __init__(self, **kw):
            seen.update(kw)

    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setitem(__import__("sys").modules, "langchain_groq", SimpleNamespace(ChatGroq=ChatGroq))
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.delenv("GROQ_REASONING_EFFORT", raising=False)
    model._groq(0)
    assert seen["reasoning_effort"] == "low" and "model_kwargs" not in seen
    assert model._groq_structured_options() == {"method": "json_schema"}
    monkeypatch.setenv("GROQ_MODEL", "some/other-model")
    seen.clear(); model._groq(0)
    assert "reasoning_effort" not in seen and model._groq_structured_options() == {}


def test_overload_and_rate_limit_errors_are_both_recognised():
    import ast, re
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent / "app.py").read_text()
    ns = {}
    exec(re.search(r"def is_rate_limit.*?\n\n\n", src, re.S).group(0), ns)
    f = ns["is_rate_limit"]
    assert f(Exception("503 UNAVAILABLE high demand")) and f(Exception("429 RESOURCE_EXHAUSTED"))
    assert not f(Exception("404 model not found"))


def test_a_groq_client_that_cannot_be_built_never_breaks_the_app(monkeypatch):
    calls = []

    class ChatGroq:
        def __init__(self, **kw):
            calls.append(kw)
            raise ValueError("bad parameters")

    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setitem(__import__("sys").modules, "langchain_groq", SimpleNamespace(ChatGroq=ChatGroq))
    assert model._groq(0) is None and len(calls) == 2          # tried with and without reasoning_effort


def test_reasoning_effort_is_retried_without_when_the_client_rejects_it(monkeypatch):
    class ChatGroq:
        def __init__(self, **kw):
            if "reasoning_effort" in kw:
                raise ValueError("unsupported")
            self.kw = kw

    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setitem(__import__("sys").modules, "langchain_groq", SimpleNamespace(ChatGroq=ChatGroq))
    assert isinstance(model._groq(0), ChatGroq)


def test_answer_provider_setting_puts_groq_first_for_the_answer_too(builders, monkeypatch):
    made, mp = builders
    groq = Fake("groq")
    mp.setattr(model, "_groq", lambda temperature: groq)
    mp.delenv("ANSWER_PROVIDER", raising=False)
    assert model.get_llm().primary_name == "gemini"
    mp.setenv("ANSWER_PROVIDER", "groq")
    llm = model.get_llm()
    assert llm.primary is groq and llm.primary_name == "groq" and llm.fallback_name == "gemini"
    mp.setenv("ANSWER_PROVIDER", "nonsense")
    assert model.get_llm().primary_name == "gemini"          # unknown values keep the default
