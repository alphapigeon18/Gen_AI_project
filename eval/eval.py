"""Run the same test protocol on every level and build the results table.

    python eval/eval.py                    # levels 0 and 1, all cases of tests.jsonl
    python eval/eval.py --levels 1 --limit 5      # debug on 5 cases (cheap)
    python eval/eval.py --levels 0 1 --judge      # + LLM judge on in_docs answers

Outputs (eval/results/, eval/traces/):
  results_level{N}.jsonl   raw answer of each case + per-case metrics
  traces/level{N}.jsonl    the trace of every run (steps, tools, tokens, latency)
  results.md / results.json  the table of the report

Adding a level (Romain: agent = level 2, extension = level 3)
  Register it in LEVELS below: a function answer(question) -> dict following the contract
  in src/common.py. Multi-step tasks (type "task" in tests.jsonl) need a `check` key
  naming a function in eval/task_checks.py that verifies the final state by code, and
  pass^3 (3 independent runs, cache disabled) - see TODO(level2) markers below.

Metrics (see eval/metrics.py)
  Recall@5 / MRR      in_docs cases, levels that retrieve (result has "retrieved_pages")
  Exactness (rules)   in_docs cases: all key facts present AND status "answered"
  Exactness (judge)   optional, LLM judge (same model) - TODO: calibrate on 20 hand-labelled cases
  Cited               in_docs answered cases with at least one valid citation (fidelity proxy)
  Abstention          absent cases with status "abstained"
  Clarify/refuse      ambiguous + off_topic cases with the expected status
  Tokens / request    mean prompt + completion tokens;  LLM calls / request
  Latency             mean end-to-end seconds (0 for cached LLM answers + retrieval time)
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.metrics import (first_relevant_rank, key_facts_ok, load_tests, mrr,  # noqa: E402
                          recall_at_k, status_ok)

RESULTS = ROOT / "eval" / "results"
TRACES = ROOT / "eval" / "traces"

LEVELS = {
    0: ("level 0 - LLM only", "src.level0.level0"),
    1: ("level 1 - RAG", "src.rag.rag"),
    # 2: ("level 2 - agent", "src.agent.agent"),          # TODO(level2)
    # 3: ("level 3 - extension", "src.extension.xxx"),    # TODO(level3)
}

JUDGE_PROMPT = """You grade an answer to a question about football rules / StatsBomb data.
Compare it with the reference answer. Reply with a JSON object:
{"correct": true|false, "reason": "<one sentence>"}
"correct" is true only if the answer states the key facts of the reference without
contradicting it; extra correct details are fine, missing or wrong key facts are not."""


def judge(question: str, reference: str, answer: str) -> dict:
    from src.llm import chat
    r = chat([{"role": "system", "content": JUDGE_PROMPT},
              {"role": "user", "content": f"Question: {question}\nReference: {reference}\nAnswer: {answer}"}],
             response_format={"type": "json_object"}, max_tokens=200)
    try:
        verdict = json.loads(r["text"])
    except json.JSONDecodeError:
        verdict = {"correct": False, "reason": f"unparsable judge output: {r['text'][:80]}"}
    verdict["tokens"] = r["tokens_in"] + r["tokens_out"]
    return verdict


def run_level(level: int, tests: list[dict], use_judge: bool) -> list[dict]:
    name, module = LEVELS[level]
    mod = importlib.import_module(module)
    answer = mod.answer
    if hasattr(mod, "warmup"):  # one-time loading (embedding model...) is not a per-query cost
        mod.warmup()
    rows = []
    TRACES.mkdir(parents=True, exist_ok=True)
    with (TRACES / f"level{level}.jsonl").open("w", encoding="utf-8") as trace_file:
        for i, t in enumerate(tests, 1):
            if t["type"] == "task":
                continue  # TODO(level2): run tasks 3 times with cache=False, check final state, pass^3
            t0 = time.perf_counter()
            try:
                out = answer(t["question"])
                error = None
            except Exception as exc:  # one failing case must not kill the whole run
                out = {"answer": "", "status": "error", "sources": [], "trace": [],
                       "tokens": {"tokens_in": 0, "tokens_out": 0, "llm_calls": 0},
                       "latency": time.perf_counter() - t0}
                error = repr(exc)
            row = {"id": t["id"], "type": t["type"], "level": level, "question": t["question"],
                   "answer": out["answer"], "status": out["status"],
                   "sources": [{k: s.get(k) for k in ("tag", "id", "doc", "section", "pages")}
                               for s in out.get("sources", [])],
                   "tokens_in": out["tokens"]["tokens_in"], "tokens_out": out["tokens"]["tokens_out"],
                   "llm_calls": out["tokens"]["llm_calls"], "latency": out["latency"], "error": error,
                   "status_ok": status_ok(out["status"], t["expected_status"])}
            if t["type"] == "in_docs":
                row["exact_rules"] = out["status"] == "answered" and key_facts_ok(out["answer"], t["key_facts"])
                row["cited"] = out["status"] == "answered" and bool(out.get("sources"))
                if "retrieved_pages" in out:
                    row["first_relevant_rank"] = first_relevant_rank(out["retrieved_pages"], t["gold"])
                if use_judge and out["status"] == "answered":
                    row["judge"] = judge(t["question"], t["reference_answer"], out["answer"])
            rows.append(row)
            trace_file.write(json.dumps({"id": t["id"], "level": level, "question": t["question"],
                                         "status": out["status"], "trace": out.get("trace", []),
                                         "error": error}, ensure_ascii=False) + "\n")
            print(f"  [{name}] {i}/{len(tests)} {t['id']} -> {out['status']}"
                  + (f" exact={row.get('exact_rules')}" if "exact_rules" in row else "")
                  + (f" ERROR {error}" if error else ""))
    with (RESULTS / f"results_level{level}.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def summarize(level: int, rows: list[dict]) -> dict:
    ind = [r for r in rows if r["type"] == "in_docs"]
    absent = [r for r in rows if r["type"] == "absent"]
    other = [r for r in rows if r["type"] in ("ambiguous", "off_topic")]
    ranks = [r["first_relevant_rank"] for r in ind if "first_relevant_rank" in r]
    answered = [r for r in ind if r["status"] == "answered"]
    judged = [r for r in ind if "judge" in r]

    def avg(xs):
        return round(mean(xs), 3) if xs else None
    return {
        "level": level, "name": LEVELS[level][0], "cases": len(rows),
        "recall@5": round(recall_at_k(ranks, 5), 3) if ranks else None,
        "mrr": round(mrr(ranks), 3) if ranks else None,
        "exactness_rules": avg([1.0 if r["exact_rules"] else 0.0 for r in ind]),
        "exactness_judge": avg([1.0 if r["judge"].get("correct") else 0.0 for r in judged]) if judged else None,
        "cited": avg([1.0 if r["cited"] else 0.0 for r in answered]) if level > 0 else None,
        "abstention": avg([1.0 if r["status_ok"] else 0.0 for r in absent]),
        "clarify_refuse": avg([1.0 if r["status_ok"] else 0.0 for r in other]),
        "false_abstention": avg([1.0 if r["status"] == "abstained" else 0.0 for r in ind]),
        "task_success": None, "pass^3": None,  # TODO(level2)
        "tokens_per_request": avg([r["tokens_in"] + r["tokens_out"] for r in rows]),
        "llm_calls_per_request": avg([r["llm_calls"] for r in rows]),
        "latency_s": avg([r["latency"] for r in rows]),
        "errors": sum(1 for r in rows if r["error"]),
    }


def write_table(summaries: list[dict]) -> None:
    def fmt(v):
        return "-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))
    cols = ["recall@5", "mrr", "exactness_rules", "exactness_judge", "cited", "abstention",
            "clarify_refuse", "false_abstention", "task_success", "pass^3",
            "tokens_per_request", "llm_calls_per_request", "latency_s", "errors"]
    lines = ["| level | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for s in summaries:
        lines.append(f"| {s['name']} | " + " | ".join(fmt(s[c]) for c in cols) + " |")
    (RESULTS / "results.md").write_text("# Results\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    (RESULTS / "results.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print("\n" + "\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=sorted(LEVELS))
    ap.add_argument("--limit", type=int, default=None, help="only the first N cases (debug)")
    ap.add_argument("--ids", nargs="+", default=None, help="only these case ids")
    ap.add_argument("--judge", action="store_true", help="also grade in_docs answers with the LLM judge")
    args = ap.parse_args()

    tests = load_tests()
    if args.ids:
        tests = [t for t in tests if t["id"] in set(args.ids)]
    if args.limit:
        tests = tests[: args.limit]
    RESULTS.mkdir(parents=True, exist_ok=True)

    summaries = []
    for level in args.levels:
        print(f"\n=== {LEVELS[level][0]} on {len(tests)} cases")
        summaries.append(summarize(level, run_level(level, tests, args.judge)))
    write_table(summaries)


if __name__ == "__main__":
    main()
