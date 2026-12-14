from contextiq.ingestion.loaders import load_document


def main():

    file_path = "data/raw/reportmainpage final (1) (1).docx"

    documents = load_document(file_path)

    print(f"Total documents extracted: {len(documents)}")

    for document in documents:

        print("\nMetadata:")
        print(document.metadata)

        print("\nExtracted Text:")
        print(document.page_content[:500])


if __name__ == "__main__":
    main()