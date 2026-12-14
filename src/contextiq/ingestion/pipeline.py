import time
from pathlib import Path
from typing import Callable

from contextiq.access.policy import AUDIENCES, DEPARTMENTS, UserContext, build_filter
from contextiq.ingestion.loaders import load_document
from contextiq.ingestion.text_splitter import split_documents
from contextiq.retrieval.retriever import load_vector_store

# Gemini free tier: 100 embedding requests/minute (each chunk = 1 request).
BATCH_SIZE = 40              # chunks per call
MIN_SECONDS_PER_BATCH = 30   # => at most ~80 chunks/minute
RETRY_WAIT_SECONDS = 60
MAX_RETRIES = 5


def list_indexed_files(for_user: UserContext | None = None) -> list[str]:
    """File names with chunks in the store.

    for_user=None lists every file (internal use, e.g. duplicate checks).
    Pass a UserContext to list only what that user may see.
    """
    where = build_filter(for_user) if for_user is not None else None
    data = load_vector_store().get(where=where, include=["metadatas"])
    return sorted({m["file_name"] for m in data["metadatas"] if m and m.get("file_name")})


def delete_file(file_name: str) -> None:
    """Remove every chunk belonging to one file."""
    load_vector_store()._collection.delete(where={"file_name": file_name})


def _is_rate_limit(error: Exception) -> bool:
    text = str(error)
    return "429" in text or "RESOURCE_EXHAUSTED" in text or "quota" in text.lower()


def _add_with_retry(store, batch) -> None:
    for attempt in range(MAX_RETRIES + 1):
        try:
            store.add_documents(batch)
            return
        except Exception as error:
            if not _is_rate_limit(error) or attempt == MAX_RETRIES:
                raise
            time.sleep(RETRY_WAIT_SECONDS)


def ingest_file(
    file_path: str,
    *,
    audience: str = "internal",
    department: str = "all",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    on_progress: Callable[[int, int], None] | None = None,
) -> int:
    """Load, tag, split and index one file, throttled for the free tier.

    audience/department decide who can retrieve the file (see access/policy.py).
    The default audience is "internal", so a forgotten tag never makes a file public.
    Returns chunks added, or 0 if the file is already indexed. If indexing fails,
    the file's partial chunks are removed so it can be retried cleanly.
    """
    audience, department = audience.strip().lower(), department.strip().lower()
    if audience not in AUDIENCES:
        raise ValueError(f"audience must be one of {AUDIENCES}, got {audience!r}")
    if department not in DEPARTMENTS:
        raise ValueError(f"department must be one of {DEPARTMENTS}, got {department!r}")
    if audience == "public" and department != "all":
        raise ValueError("Public documents must use department 'all'")

    name = Path(file_path).name
    if name in list_indexed_files():
        return 0

    chunks = split_documents(load_document(file_path), chunk_size, chunk_overlap)
    if not chunks:
        raise ValueError(f"No readable text found in {name}")
    for chunk in chunks:
        chunk.metadata["audience"] = audience
        chunk.metadata["department"] = department

    store = load_vector_store()
    total = len(chunks)
    try:
        for start in range(0, total, BATCH_SIZE):
            began = time.monotonic()
            _add_with_retry(store, chunks[start : start + BATCH_SIZE])
            done = min(start + BATCH_SIZE, total)
            if on_progress:
                on_progress(done, total)
            if done < total:  # pace the next batch
                wait = MIN_SECONDS_PER_BATCH - (time.monotonic() - began)
                if wait > 0:
                    time.sleep(wait)
    except Exception:
        delete_file(name)  # don't leave a half-indexed file behind
        raise

    return total
