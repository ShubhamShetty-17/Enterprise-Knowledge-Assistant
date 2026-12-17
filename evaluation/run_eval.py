"""Evaluate ContextIQ against evaluation/questions.json.

Run from the project root:
  uv run python evaluation/run_eval.py --retrieval-only     # fast: embeddings only, no chat model
  uv run python evaluation/run_eval.py                      # full: calls Gemini (about 3 calls per case)

Options:  --limit N   --category NAME   --delay SECONDS (pause between cases, default 4)
          --resume    (skip cases already finished in an earlier, interrupted run)
Results go to evaluation/results/.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)                      # data/chroma_db is a relative path
sys.path.insert(0, str(ROOT / "src"))

from contextiq.config.settings import MODEL_NAME  # noqa: E402
from contextiq.evaluation.scoring import (  # noqa: E402
    make_user, render_report, score_case, score_retrieval, summarize,
)
from contextiq.retrieval.retriever import retrieve  # noqa: E402

QUESTIONS = ROOT / "evaluation" / "questions.json"
RESULTS_DIR = ROOT / "evaluation" / "results"
RATE_LIMIT_WAIT = 60
MAX_RATE_LIMIT_RETRIES = 3


def is_rate_limit(error: Exception) -> bool:
    """True for "too many requests" and for "the model is overloaded" (503) errors."""
    text = str(error)
    return ("429" in text or "503" in text or "RESOURCE_EXHAUSTED" in text or "UNAVAILABLE" in text
            or "high demand" in text or "quota" in text.lower())


def retrieval_check(case: dict) -> tuple[dict, list[str]]:
    """Search as this user would, with no chat model involved."""
    docs = retrieve(case.get("query") or case["question"], k=4, user=make_user(case["user"]))
    sources = [d["source"] for d in docs]
    return score_retrieval(case, sources), sources


def ask_with_retries(graph, case: dict) -> dict:
    """Ask the graph, waiting out rate limits. Returns the result plus time spent waiting."""
    from contextiq.agents.graph import ask

    waited, retries = 0.0, 0
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        try:
            result = ask(case["question"], graph=graph, user=make_user(case["user"]),
                         history=case.get("history"))
            return {**result, "_waited": waited, "_retries": retries}
        except Exception as error:
            if is_rate_limit(error) and attempt < MAX_RATE_LIMIT_RETRIES:
                print(f"    rate limited, waiting {RATE_LIMIT_WAIT}s ...")
                time.sleep(RATE_LIMIT_WAIT)
                waited += RATE_LIMIT_WAIT
                retries += 1
                continue
            return {"error": f"{type(error).__name__}: {str(error)[:200]}", "_waited": waited, "_retries": retries}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--category")
    parser.add_argument("--delay", type=float, default=4.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--ids", help="comma-separated case ids, e.g. C09,U03")
    args = parser.parse_args()

    cases = json.loads(QUESTIONS.read_text())
    if args.category:
        cases = [c for c in cases if c["category"] == args.category]
    if args.retrieval_only:   # only cases with a file to find or a file that must stay hidden
        cases = [c for c in cases if c.get("sources") or c.get("forbidden_sources")]
    if args.ids:
        wanted = {i.strip().upper() for i in args.ids.split(",")}
        cases = [c for c in cases if c["id"] in wanted]
    if args.limit:
        cases = cases[: args.limit]

    mode = "retrieval" if args.retrieval_only else "full"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_path = RESULTS_DIR / f"results_{mode}.json"
    results = []
    if args.resume and results_path.exists():
        results = [r for r in json.loads(results_path.read_text())
                   if not ((r.get("score", {}).get("reasons") or [""])[0]).startswith("error")]
    done = {r["id"] for r in results}

    graph = None
    if not args.retrieval_only:
        from contextiq.agents.graph import build_graph
        graph = build_graph()

    for i, case in enumerate(cases, 1):
        if case["id"] in done:
            continue
        row = {"id": case["id"], "category": case["category"], "user": case["user"], "question": case["question"]}
        began = time.monotonic()
        waited = 0.0
        try:
            row["retrieval"], row["retrieved"] = retrieval_check(case)
            if graph is not None:
                result = ask_with_retries(graph, case)
                waited = result.get("_waited", 0.0)
                row["rate_limit_retries"] = result.get("_retries", 0)
                row.update({k: result.get(k) for k in ("answer", "answer_type", "sources", "coverage", "bailed_out")})
                row["score"] = score_case(case, result)
        except Exception as error:   # e.g. embedding quota exhausted
            row["score"] = {"passed": False, "leak": False, "reasons": [f"error: {type(error).__name__}: {str(error)[:200]}"]}
        row["latency"] = round(max(time.monotonic() - began - waited, 0.0), 1)   # rate-limit waits excluded
        results.append(row)
        results_path.write_text(json.dumps(results, indent=1))     # saved after every case

        status = "PASS" if row.get("score", {}).get("passed") else ("hit" if row["retrieval"].get("hit") else "....")
        if args.retrieval_only:
            r = row["retrieval"]
            status = "LEAK" if r["retrieval_leak"] else ("hit " if r.get("hit", True) else "MISS")
        elif not row["score"]["passed"]:
            status = "FAIL"
        print(f"[{i:2}/{len(cases)}] {status} {case['id']:4} {case['question'][:60]}")
        if graph is not None and i < len(cases):
            time.sleep(args.delay)

    summary = summarize(results)
    report = render_report(summary, results, datetime.now().strftime("%Y-%m-%d %H:%M"), MODEL_NAME)
    report_path = RESULTS_DIR / ("report_retrieval.md" if args.retrieval_only else "report.md")
    report_path.write_text(report)
    print("\n" + report)
    print(f"\nSaved {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
