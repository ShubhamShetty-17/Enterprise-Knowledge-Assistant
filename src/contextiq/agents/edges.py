from typing import Literal

from contextiq.agents.state import GraphState

MAX_SEARCHES = 2  # total search attempts before giving up


def route_after_understanding(state: GraphState) -> Literal["retrieve", "end"]:
    return "retrieve" if state.get("intent") == "knowledge" else "end"


def route_after_grading(state: GraphState) -> Literal["generate", "rewrite_query", "fallback"]:
    if state.get("coverage") in ("answers", "partial"):
        return "generate"
    if state.get("searches", 0) < MAX_SEARCHES:
        return "rewrite_query"
    return "fallback"
