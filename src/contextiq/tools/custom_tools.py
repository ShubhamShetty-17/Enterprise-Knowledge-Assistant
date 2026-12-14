from typing import TypedDict


class GraphState(TypedDict, total=False):
    question: str            # the user's original question
    search_query: str        # query actually sent to the vector store
    documents: list[dict]    # retrieved chunks (see retriever.retrieve)
    is_relevant: bool        # grader verdict on the retrieved chunks
    retries: int             # number of query rewrites so far
    answer: str              # final answer
