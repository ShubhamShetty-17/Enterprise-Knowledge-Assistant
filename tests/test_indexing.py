import os

import pytest
from dotenv import load_dotenv
from langchain_core.documents import Document

from contextiq.ingestion.indexing import create_vector_store


load_dotenv()


def test_create_vector_store(tmp_path, monkeypatch):

    # Use a temporary database for testing
    monkeypatch.setattr(
        "contextiq.ingestion.indexing.CHROMA_DB_PATH",
        str(tmp_path / "test_chroma_db")
    )

    # Sample documents
    chunks = [
        Document(
            page_content="ContextIQ is an Agentic AI knowledge assistant.",
            metadata={"source": "test.txt", "chunk_index": 0}
        ),
        Document(
            page_content="Machine learning helps computers learn from data.",
            metadata={"source": "test.txt", "chunk_index": 1}
        )
    ]

    # Create vector store
    vector_store = create_vector_store(chunks)

    # Verify documents were stored
    assert vector_store._collection.count() == 2

    # Test semantic retrieval
    results = vector_store.similarity_search(
        "What is ContextIQ?",
        k=1
    )

    assert len(results) == 1
    assert "Agentic AI knowledge assistant" in results[0].page_content
