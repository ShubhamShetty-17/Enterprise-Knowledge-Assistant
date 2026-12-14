from typing import TypedDict

from contextiq.access.policy import UserContext


class GraphState(TypedDict, total=False):
    question: str            # the user's latest message
    user: UserContext        # who is asking (decides which documents can be retrieved)
    user_name: str           # display name, used for greetings
    history: list[dict]      # earlier messages: [{"role": "user"|"assistant", "content": str}]
    intent: str              # chitchat | knowledge | unclear | off_topic
    search_query: str        # standalone query sent to the vector store
    documents: list[dict]    # retrieved chunks (see retriever.retrieve)
    coverage: str            # answers | partial | none (grader verdict)
    searches: int            # searches done so far
    answer: str              # final reply (citations removed)
    cited_sources: list[str] # files the answer actually cites
    answer_type: str         # answer | partial | chitchat | clarify | off_topic | no_results | weak_match
