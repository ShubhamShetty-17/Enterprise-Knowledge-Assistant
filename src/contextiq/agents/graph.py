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


def build_graph():
    workflow = StateGraph(GraphState)

    workflow.add_node("understand", understand)
    workflow.add_node("retrieve", retrieve_documents)
    workflow.add_node("grade", grade_documents)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("generate", generate_answer)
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
    result = graph.invoke(
        {
            "question": question,
            "user": user or UserContext(),
            "user_name": user_name,
            "history": history or [],
            "searches": 0,
        }
    )
    answer_type = result.get("answer_type", "answer")
    cited = answer_type in ("answer", "partial")
    sources = result.get("cited_sources", []) if cited else []
    return {
        "answer": result["answer"],
        "answer_type": answer_type,
        "sources": sources,
        "searches": result.get("searches", 0),
    }
