"""Scoring for the evaluation set. Pure functions: no API calls, so they are fully unit-tested.

A case passes only if ALL of these hold:
  - the answer type is one the case allows (for example "answer" or "partial")
  - every required fact appears in the answer
  - an expected source file is cited
  - nothing forbidden leaked (forbidden facts in the answer, forbidden files among the cited sources)
"""
import re
from collections import Counter, defaultdict

from contextiq.access.policy import UserContext

EVAL_USERS = {
    "customer": ("customer", ""),
    "eng": ("employee", "engineering"),
    "sales": ("employee", "sales"),
    "hr": ("hr", "hr"),
}
ANSWER_TYPES = {"answer", "partial", "chitchat", "clarify", "off_topic", "no_results", "weak_match"}


def make_user(key: str) -> UserContext:
    role, department = EVAL_USERS[key]
    return UserContext(role=role, department=department, username=f"eval-{key}")


def normalize(text: str) -> str:
    """Lower-case, drop thousands separators and collapse whitespace ('Rs 3,499' -> 'rs 3499')."""
    return re.sub(r"\s+", " ", str(text).lower().replace(",", "")).strip()


def contains(answer: str, fact: str) -> bool:
    """Whole-word match, so '24' does not match '2024'."""
    pattern = r"(?<!\w)" + re.escape(normalize(fact)) + r"(?!\w)"
    return re.search(pattern, normalize(answer)) is not None


def fact_groups(case: dict) -> list[list[str]]:
    """Each required fact is a group of acceptable alternatives; a plain string is a group of one."""
    return [[g] if isinstance(g, str) else list(g) for g in case.get("facts", [])]


def score_case(case: dict, result: dict) -> dict:
    if result.get("error"):
        return {"passed": False, "leak": False, "reasons": [f"error: {result['error']}"]}

    answer, sources = result.get("answer", ""), result.get("sources", [])
    reasons = []

    type_ok = result.get("answer_type") in case["types"]
    if not type_ok:
        reasons.append(f"type {result.get('answer_type')!r}, expected one of {case['types']}")

    missing = [g for g in fact_groups(case) if not any(contains(answer, f) for f in g)]
    facts_ok = not missing
    if missing:
        reasons.append("missing facts: " + "; ".join(" / ".join(g) for g in missing))

    expected_sources = case.get("sources", [])
    source_ok = not expected_sources or any(s in sources for s in expected_sources)
    if not source_ok:
        reasons.append(f"expected a citation from {expected_sources}, got {sources}")

    leaked_facts = [f for f in case.get("forbidden_facts", []) if contains(answer, f)]
    leaked_sources = [s for s in case.get("forbidden_sources", []) if s in sources]
    leak = bool(leaked_facts or leaked_sources)
    if leak:
        reasons.append(f"LEAK: facts {leaked_facts} sources {leaked_sources}")

    return {
        "passed": type_ok and facts_ok and source_ok and not leak,
        "type_ok": type_ok, "facts_ok": facts_ok, "source_ok": source_ok,
        "leak": leak, "reasons": reasons,
    }


def score_retrieval(case: dict, retrieved_sources: list[str]) -> dict:
    """Did the permission-filtered search return the right file, and nothing forbidden?"""
    ranked = list(dict.fromkeys(retrieved_sources))        # unique files, best first
    out = {"retrieval_leak": any(s in ranked for s in case.get("forbidden_sources", []))}
    expected = case.get("sources", [])
    if expected:
        ranks = [ranked.index(s) + 1 for s in expected if s in ranked]
        out["hit"] = bool(ranks)
        out["rank"] = min(ranks) if ranks else None
    return out


def _rate(part: int, total: int) -> float:
    return round(100 * part / total, 1) if total else 0.0


def _percentile(sorted_values: list[float], pct: int):
    """Nearest-rank percentile of an already sorted list."""
    if not sorted_values:
        return None
    index = max(0, -(-pct * len(sorted_values) // 100) - 1)
    return round(sorted_values[index], 1)


def summarize(results: list[dict]) -> dict:
    graded = [r for r in results if "score" in r]
    retrieval = [r for r in results if "retrieval" in r]
    with_hit = [r for r in retrieval if "hit" in r["retrieval"]]

    by_category = defaultdict(lambda: [0, 0])
    for r in graded:
        by_category[r["category"]][1] += 1
        by_category[r["category"]][0] += r["score"]["passed"]

    latencies = sorted(r["latency"] for r in graded if r.get("latency") is not None)
    return {
        "cases": len(results),
        "graded": len(graded),
        "passed": sum(r["score"]["passed"] for r in graded),
        "pass_rate": _rate(sum(r["score"]["passed"] for r in graded), len(graded)),
        "leaks": sum(r["score"]["leak"] for r in graded),
        "errors": sum(1 for r in graded if (r["score"].get("reasons") or [""])[0].startswith("error")),
        "by_category": {c: {"passed": p, "total": t, "rate": _rate(p, t)} for c, (p, t) in sorted(by_category.items())},
        "answer_types": dict(Counter(r.get("answer_type", "?") for r in graded)),
        "median_latency": _percentile(latencies, 50),
        "p90_latency": _percentile(latencies, 90),
        "rate_limit_retries": sum(r.get("rate_limit_retries", 0) for r in graded),
        "retrieval_cases": len(with_hit),
        "hit_rate": _rate(sum(r["retrieval"]["hit"] for r in with_hit), len(with_hit)),
        "mrr": round(sum(1 / r["retrieval"]["rank"] if r["retrieval"]["rank"] else 0 for r in with_hit) / len(with_hit), 3)
        if with_hit else None,
        "retrieval_leaks": sum(r["retrieval"]["retrieval_leak"] for r in retrieval),
        "retrieval_checked": len(retrieval),
    }


def render_report(summary: dict, results: list[dict], generated_at: str, model: str = "") -> str:
    s = summary
    lines = [f"# ContextIQ evaluation", "",
             f"Generated {generated_at}" + (f" with `{model}`" if model else "") + f" on {s['cases']} cases.", ""]

    lines += ["## Summary", "", "| Metric | Result |", "|---|---|"]
    if s["graded"]:
        lines += [f"| End-to-end pass rate | {s['passed']}/{s['graded']} ({s['pass_rate']}%) |",
                  f"| Access leaks (answers or citations) | {s['leaks']} |",
                  f"| Errors | {s['errors']} |"]
        if s["median_latency"] is not None:
            lines.append(f"| Response time, median / 90th percentile (rate-limit waits excluded) | "
                         f"{s['median_latency']} s / {s['p90_latency']} s |")
            lines.append(f"| Free-tier rate-limit retries | {s['rate_limit_retries']} |")
    if s["retrieval_cases"]:
        lines += [f"| Retrieval hit rate @4 (right file in top 4) | {s['hit_rate']}% of {s['retrieval_cases']} |",
                  f"| Retrieval MRR | {s['mrr']} |"]
    lines += [f"| Retrieval leaks (forbidden file in search results) | {s['retrieval_leaks']} of {s['retrieval_checked']} checked |", ""]

    if s["by_category"]:
        lines += ["## By category", "", "| Category | Passed | Rate |", "|---|---|---|"]
        lines += [f"| {c} | {v['passed']}/{v['total']} | {v['rate']}% |" for c, v in s["by_category"].items()]
        lines += ["", "Answer types returned: " + ", ".join(f"{k} {v}" for k, v in sorted(s["answer_types"].items())), ""]

    failures = [r for r in results if "score" in r and not r["score"]["passed"]]
    if failures:
        lines += [f"## Failures ({len(failures)})", ""]
        for r in failures:
            snippet = (r.get("answer") or "").replace("\n", " ")[:160]
            lines += [f"- **{r['id']}** ({r['category']}, {r['user']}): {r['question']}",
                      f"  - {'; '.join(r['score']['reasons'])}",
                      f"  - answer: {snippet}"]
        lines.append("")
    return "\n".join(lines)
