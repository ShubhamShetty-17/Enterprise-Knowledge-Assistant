from langchain_chroma import Chroma

from contextiq.access.policy import UserContext, build_filter
from contextiq.ingestion import indexing


def load_vector_store() -> Chroma:
    """Open the persisted Chroma DB without re-indexing."""
    return Chroma(
        collection_name=indexing.COLLECTION_NAME,
        persist_directory=indexing.CHROMA_DB_PATH,
        embedding_function=indexing.get_embedding_model(),
    )


def retrieve(
    query: str,
    k: int = 4,
    vector_store: Chroma | None = None,
    user: UserContext | None = None,
) -> list[dict]:
    """Top-k chunks the given user is allowed to see.

    With no user, the search is limited to public documents (secure by default).
    """
    if not query or not query.strip():
        raise ValueError("Query must not be empty.")

    store = vector_store or load_vector_store()
    access_filter = build_filter(user)
    kwargs = {"filter": access_filter} if access_filter else {}
    results = store.similarity_search_with_score(query, k=k, **kwargs)

    return [
        {
            "content": doc.page_content,
            "source": doc.metadata.get("file_name") or doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page"),
            "chunk_index": doc.metadata.get("chunk_index"),
            "audience": doc.metadata.get("audience"),
            "department": doc.metadata.get("department"),
            "score": float(score),  # Chroma distance: lower = more similar
        }
        for doc, score in results
    ]


def format_context(results: list[dict]) -> str:
    """Prompt-ready context block with source labels."""
    blocks = []
    for r in results:
        page = f", page {r['page']}" if r.get("page") else ""
        blocks.append(f"[Source: {r['source']}{page}]\n{r['content']}")
    return "\n\n".join(blocks)
