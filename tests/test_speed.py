from contextiq.agents import graph as g
from contextiq.ingestion import indexing
from contextiq.retrieval import retriever as r


def test_vector_store_is_opened_once_per_database(monkeypatch):
    opened = []
    r.clear_store_cache()
    monkeypatch.setattr(r, "Chroma", lambda **kw: opened.append(kw) or object())
    monkeypatch.setattr(indexing, "get_embedding_model", lambda: "emb", raising=False)
    monkeypatch.setattr(indexing, "CHROMA_DB_PATH", "a", raising=False)
    first, second = r.load_vector_store(), r.load_vector_store()
    assert first is second and len(opened) == 1
    monkeypatch.setattr(indexing, "CHROMA_DB_PATH", "b", raising=False)
    assert r.load_vector_store() is not first and len(opened) == 2     # another database, another store
    r.clear_store_cache()


def test_timed_step_prints_and_returns_the_steps_result(capsys):
    out = g.timed("grade", lambda state: {"coverage": state["x"]})({"x": "answers"})
    assert out == {"coverage": "answers"} and "[timing] grade:" in capsys.readouterr().out


def test_timed_step_still_prints_when_the_step_fails(capsys):
    def boom(state):
        raise RuntimeError("x")
    try:
        g.timed("retrieve", boom)({})
    except RuntimeError:
        pass
    assert "[timing] retrieve:" in capsys.readouterr().out
