import sys
from pathlib import Path

from contextiq.ingestion.indexing import create_vector_store
from contextiq.ingestion.loaders import load_document
from contextiq.ingestion.text_splitter import split_documents


def main(paths: list[str]) -> None:
    if not paths:
        sys.exit("Usage: python scripts/index_documents.py /mnt/storage/major_project_contextiq/data/raw/mini project logbook 2 final(1)-1.pdf [/mnt/storage/major_project_contextiq/data/raw/reportmainpage final (1) (1).docx]")

    all_chunks = []
    for p in paths:
        docs = load_document(p)
        chunks = split_documents(docs)
        print(f"{Path(p).name}: {len(docs)} pages/sections -> {len(chunks)} chunks")
        all_chunks.extend(chunks)

    create_vector_store(all_chunks)
    print(f"Indexed {len(all_chunks)} chunks into data/chroma_db")


if __name__ == "__main__":
    main(sys.argv[1:])