from contextiq.ingestion.loaders import load_document
from contextiq.ingestion.text_splitter import split_documents


def main():

    file_path = "data/raw/reportmainpage final (1) (1).docx"

    # Step 1: Load document
    documents = load_document(file_path)

    print("Original documents:", len(documents))

    # Step 2: Split documents
    chunks = split_documents(
        documents,
        chunk_size=1000,
        chunk_overlap=200
    )

    print("Total chunks generated:", len(chunks))

    # Step 3: Display chunks
    for chunk in chunks:

        print("\n-----------------------------")

        print("Chunk Index:", chunk.metadata["chunk_index"])

        print("Metadata:", chunk.metadata)

        print("Chunk Length:", len(chunk.page_content))

        print("Content:")
        print(chunk.page_content[:300])


if __name__ == "__main__":
    main()