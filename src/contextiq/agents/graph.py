import time

from langgraph.graph import END, START, StateGraph

from contextiq.access.policy import UserContext
from contextiq.agents.edges import route_after_grading, route_after_understanding
from contextiq.agents.nodes import (
    fallback,
    generate_answer,
    grade_documents,
    retrieve_documents,
    rewrite_query,
    understand,
)
from contextiq.agents.state import GraphState


def timed(name: str, step):
    """Print how long a graph step took. Shows up in the hosting dashboard's logs, which is how to
    tell whether a slow answer is the model, the search or the server."""
    def run(state):
        began = time.monotonic()
        try:
            return step(state)
        finally:
            print(f"[timing] {name}: {time.monotonic() - began:.2f}s", flush=True)
    return run


def build_graph():
    workflow = StateGraph(GraphState)

    workflow.add_node("understand", timed("understand", understand))
    workflow.add_node("retrieve", timed("retrieve", retrieve_documents))
    workflow.add_node("grade", timed("grade", grade_documents))
    workflow.add_node("rewrite_query", timed("rewrite_query", rewrite_query))
    workflow.add_node("generate", timed("generate", generate_answer))
    workflow.add_node("fallback", fallback)

    workflow.add_edge(START, "understand")
    workflow.add_conditional_edges(
        "understand", route_after_understanding, {"retrieve": "retrieve", "end": END}
    )
    workflow.add_edge("retrieve", "grade")
    workflow.add_conditional_edges(
        "grade",
        route_after_grading,
        {"generate": "generate", "rewrite_query": "rewrite_query", "fallback": "fallback"},
    )
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("generate", END)
    workflow.add_edge("fallback", END)

    return workflow.compile()


def ask(
    question: str,
    graph=None,
    user: UserContext | None = None,
    history: list[dict] | None = None,
    user_name: str = "",
) -> dict:
    """Answer one message.

    history: earlier messages [{"role": "user"|"assistant", "content": ...}], oldest first.
    No user = anonymous customer (public documents only).
    """
    graph = graph or build_graph()
    began = time.monotonic()
    result = graph.invoke(
        {
            "question": question,
            "user": user or UserContext(),
            "user_name": user_name,
            "history": history or [],
            "searches": 0,
        }
    )
    print(f"[timing] total: {time.monotonic() - began:.2f}s", flush=True)
    answer_type = result.get("answer_type", "answer")
    cited = answer_type in ("answer", "partial")
    sources = result.get("cited_sources", []) if cited else []
    return {
        "answer": result["answer"],
        "answer_type": answer_type,
        "sources": sources,
        "searches": result.get("searches", 0),
        "coverage": result.get("coverage"),          # grader verdict, kept for debugging and evaluation
        "bailed_out": bool(result.get("bailed_out")),  # True when the answer step said NO_ANSWER
    }
