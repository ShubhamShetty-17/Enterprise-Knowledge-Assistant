from pathlib import Path

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document


# Persistent vector database location
CHROMA_DB_PATH = "data/chroma_db"

# Collection name
COLLECTION_NAME = "contextiq_documents"


def get_embedding_model():

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
    )

    return embeddings


def create_vector_store(
    chunks: list[Document]
) -> Chroma:

    if not chunks:
        raise ValueError("No document chunks provided")

    embeddings = get_embedding_model()

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DB_PATH
    )

    return vector_store