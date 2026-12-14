from dotenv import load_dotenv
from langchain_core.documents import Document

from contextiq.access.policy import UserContext
from contextiq.ingestion.indexing import create_vector_store
from contextiq.retrieval.retriever import format_context, retrieve

import pytest

load_dotenv()


def test_retrieve(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "contextiq.ingestion.indexing.CHROMA_DB_PATH",
        str(tmp_path / "test_chroma_db"),
    )
    tags = {"audience": "public", "department": "all"}
    chunks = [
        Document(page_content="ContextIQ is an Agentic AI knowledge assistant.",
                 metadata={"source": "test.txt", "file_name": "test.txt", "chunk_index": 0, **tags}),
        Document(page_content="Machine learning helps computers learn from data.",
                 metadata={"source": "test.txt", "file_name": "test.txt", "chunk_index": 1, **tags}),
    ]
    store = create_vector_store(chunks)

    results = retrieve("What is ContextIQ?", k=1, vector_store=store, user=UserContext())

    assert len(results) == 1
    assert results[0]["source"] == "test.txt"
    assert "Agentic AI" in results[0]["content"]
    assert "[Source: test.txt" in format_context(results)


def test_empty_query_rejected():
    with pytest.raises(ValueError):
        retrieve("   ")