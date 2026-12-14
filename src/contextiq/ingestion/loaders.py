from pathlib import Path

import fitz
from docx import Document as DocxDocument

from langchain_core.documents import Document


def load_pdf(file_path: str) -> list[Document]:

    documents = []

    path = Path(file_path)

    pdf = fitz.open(path)

    try:
        for page_number, page in enumerate(pdf):

            text = page.get_text("text").strip()

            if not text:
                continue

            document = Document(
                page_content=text,
                metadata={
                    "source": str(path.resolve()),
                    "file_name": path.name,
                    "file_type": "pdf",
                    "page": page_number + 1
                }
            )

            documents.append(document)

    finally:
        pdf.close()

    return documents


def load_docx(file_path: str) -> list[Document]:

    path = Path(file_path)

    doc = DocxDocument(path)

    content = []

    # Extract paragraphs
    for paragraph in doc.paragraphs:

        text = paragraph.text.strip()

        if text:
            content.append(text)

    # Extract tables
    for table in doc.tables:

        for row in table.rows:

            row_text = " | ".join(
                cell.text.strip() for cell in row.cells
            )

            if row_text.strip():
                content.append(row_text)

    full_text = "\n".join(content)

    if not full_text.strip():
        return []

    document = Document(
        page_content=full_text,
        metadata={
            "source": str(path.resolve()),
            "file_name": path.name,
            "file_type": "docx"
        }
    )

    return [document]


def load_document(file_path: str) -> list[Document]:

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix.lower() == ".pdf":
        return load_pdf(str(path))

    elif path.suffix.lower() == ".docx":
        return load_docx(str(path))

    else:
        raise ValueError(
            f"Unsupported file format: {path.suffix}"
        )