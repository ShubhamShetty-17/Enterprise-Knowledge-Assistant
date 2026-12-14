from langchain_google_genai import ChatGoogleGenerativeAI

from contextiq.config.settings import (
    GOOGLE_API_KEY,
    MODEL_NAME
)

def get_llm(temperature: float = 0.3):

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=GOOGLE_API_KEY,
        temperature=0.3,
        max_retries=2
    )

    return llm