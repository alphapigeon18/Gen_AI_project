"""Run the same test protocol on every level and build the results table.

    python eval.py                         # (repo root) every level 0-3, all 46 cases of tests.jsonl
    python eval/eval.py --levels 1 --limit 5      # debug on 5 cases (cheap)
    python eval/eval.py --levels 2 3 --ids T01 T07 --trials 1   # a few tasks, one trial
    python eval/eval.py --levels 0 1 --judge      # + LLM judge on in_docs answers

Outputs (eval/results/, eval/traces/):
  results_level{N}.jsonl   raw answer of each case + per-case metrics
  traces/level{N}.jsonl    the trace of every run (steps, tools, tokens, latency)
  results.md / results.json  the table of the report

Levels: LEVELS below maps each level to a module exposing answer(question) -> dict
  (contract in src/common.py). Levels 2 and 3 also run the multi-step tasks (type "task"):
  each task is run --trials times (default 3) with the LLM cache DISABLED, in a fresh
  workspace, with a simulated user who approves or declines the confirmation as written in
  the case ("confirm"); the function named by "check" (eval/task_checks.py) verifies the
  final state by code. Task success = share of successful runs; pass^3 = share of tasks
  whose 3 runs all succeed. Levels 0 and 1 have no tools: tasks are not applicable ("-").

Metrics (see eval/metrics.py)
  Recall@5 / MRR      in_docs cases, levels that retrieve (result has "retrieved_pages")
  Exactness (rules)   in_docs cases: all key facts present AND status "answered"
  Exactness (judge)   optional, LLM judge (same model), calibrated by eval/judge_calibration.py
  Cited               in_docs answered cases with at least one valid citation (fidelity proxy)
  Abstention          absent cases with status "abstained"
  Clarify/refuse      ambiguous + off_topic cases with the expected status
  Tokens / request    mean prompt + completion tokens;  LLM calls / request
  Latency             mean end-to-end seconds (0 for cached LLM answers + retrieval time)
  Task success, pass^3, tokens / task, latency / task   levels 2 and 3

Provenance: results.md starts with the model and endpoint that produced the numbers (from .env),
the date, and the cost these measured tokens would have at the reference price
(REFERENCE_PRICE_IN / REFERENCE_PRICE_OUT, USD per million tokens; default gpt-6-luna,
0.10 / 0.50). That projection is a computation on measured tokens, labelled as such.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import time
from datetime import datetime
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
    2: ("level 2 - agent", "src.agent.agent"),
    3: ("level 3 - ReWOO", "src.extension.rewoo"),
}
TOOL_LEVELS = {2, 3}
WORKSPACES = ROOT / "eval" / "workspaces"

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


def _fresh_workspace(level: int, case_id: str, trial: int | None = None) -> Path:
    ws = WORKSPACES / f"level{level}" / (case_id if trial is None else f"{case_id}_run{trial}")
    shutil.rmtree(ws, ignore_errors=True)
    return ws


def run_task(level: int, answer, t: dict, trials: int, trace_file) -> dict:
    """Run one multi-step task `trials` times (cache off), check the final state by code."""
    from eval.task_checks import CHECKS
    check = CHECKS[t["check"]]
    runs = []
    for k in range(1, trials + 1):
        ws = _fresh_workspace(level, t["id"], k)
        t0 = time.perf_counter()
        try:
            out = answer(t["question"], workspace=ws, cache=False,
                         confirm=lambda pending: t.get("confirm") == "approve")
            ok, why = check(out, ws, t)
            error = None
        except Exception as exc:
            out = {"answer": "", "status": "error", "trace": [], "published": [], "confirmations": [],
                   "tokens": {"tokens_in": 0, "tokens_out": 0, "llm_calls": 0},
                   "latency": time.perf_counter() - t0}
            ok, why, error = False, "run crashed", repr(exc)
        runs.append({"trial": k, "success": ok, "reason": why, "status": out["status"],
                     "answer": out["answer"], "published": out.get("published", []),
                     "confirmations": out.get("confirmations", []),
                     "tokens_in": out["tokens"]["tokens_in"], "tokens_out": out["tokens"]["tokens_out"],
                     "llm_calls": out["tokens"]["llm_calls"], "latency": out["latency"], "error": error})
        trace_file.write(json.dumps({"id": t["id"], "level": level, "trial": k, "question": t["question"],
                                     "status": out["status"], "success": ok, "reason": why,
                                     "trace": out.get("trace", []), "error": error},
                                    ensure_ascii=False, default=str) + "\n")
        print(f"      trial {k}: {'OK ' if ok else 'FAIL'} {why}" + (f" ERROR {error}" if error else ""))
    return {"id": t["id"], "type": "task", "level": level, "question": t["question"], "runs": runs,
            "success_rate": mean(1.0 if r["success"] else 0.0 for r in runs),
            "pass3": all(r["success"] for r in runs) and len(runs) >= 3,
            "pass_all": all(r["success"] for r in runs),
            "tokens_in": mean(r["tokens_in"] for r in runs), "tokens_out": mean(r["tokens_out"] for r in runs),
            "llm_calls": mean(r["llm_calls"] for r in runs), "latency": mean(r["latency"] for r in runs),
            "error": next((r["error"] for r in runs if r["error"]), None)}


def run_level(level: int, tests: list[dict], use_judge: bool, trials: int = 3) -> list[dict]:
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
                if level in TOOL_LEVELS:
                    print(f"  [{name}] {i}/{len(tests)} {t['id']} (task, {trials} trials)")
                    rows.append(run_task(level, answer, t, trials, trace_file))
                continue  # levels 0 / 1 have no tools: tasks are not applicable
            t0 = time.perf_counter()
            try:
                kwargs = {"workspace": _fresh_workspace(level, t["id"])} if level in TOOL_LEVELS else {}
                out = answer(t["question"], **kwargs)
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
                if "retrieved_pages" in out or level in TOOL_LEVELS:
                    # an agent that never called search_rules retrieved nothing: counted as a miss
                    row["first_relevant_rank"] = first_relevant_rank(out.get("retrieved_pages", []), t["gold"])
                if use_judge and out["status"] == "answered":
                    row["judge"] = judge(t["question"], t["reference_answer"], out["answer"])
            rows.append(row)
            trace_file.write(json.dumps({"id": t["id"], "level": level, "question": t["question"],
                                         "status": out["status"], "trace": out.get("trace", []),
                                         "error": error}, ensure_ascii=False, default=str) + "\n")
            print(f"  [{name}] {i}/{len(tests)} {t['id']} -> {out['status']}"
                  + (f" exact={row.get('exact_rules')}" if "exact_rules" in row else "")
                  + (f" ERROR {error}" if error else ""))
    with (RESULTS / f"results_level{level}.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return rows


def summarize(level: int, rows: list[dict]) -> dict:
    ind = [r for r in rows if r["type"] == "in_docs"]
    absent = [r for r in rows if r["type"] == "absent"]
    other = [r for r in rows if r["type"] in ("ambiguous", "off_topic")]
    ranks = [r["first_relevant_rank"] for r in ind if "first_relevant_rank" in r]
    answered = [r for r in ind if r["status"] == "answered"]
    judged = [r for r in ind if "judge" in r]
    tasks = [r for r in rows if r["type"] == "task"]
    qa = [r for r in rows if r["type"] != "task"]

    def avg(xs):
        return round(mean(xs), 3) if xs else None
    # every token actually consumed: QA cases once, tasks over all their trials
    tok_in = sum(r["tokens_in"] for r in qa) + sum(x["tokens_in"] for r in tasks for x in r["runs"])
    tok_out = sum(r["tokens_out"] for r in qa) + sum(x["tokens_out"] for r in tasks for x in r["runs"])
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
        "task_success": avg([r["success_rate"] for r in tasks]),
        "pass^3": avg([1.0 if r["pass3"] else 0.0 for r in tasks]),
        "tokens_per_request": avg([r["tokens_in"] + r["tokens_out"] for r in qa]),
        "llm_calls_per_request": avg([r["llm_calls"] for r in qa]),
        "latency_s": avg([r["latency"] for r in qa]),
        "tokens_per_task": avg([r["tokens_in"] + r["tokens_out"] for r in tasks]),
        "llm_calls_per_task": avg([r["llm_calls"] for r in tasks]),
        "latency_task_s": avg([r["latency"] for r in tasks]),
        "errors": sum(1 for r in rows if r["error"]),
        "total_tokens_in": tok_in, "total_tokens_out": tok_out,
    }


def write_table(summaries: list[dict]) -> None:
    def fmt(v):
        return "-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))
    cols = ["recall@5", "mrr", "exactness_rules", "exactness_judge", "cited", "abstention",
            "clarify_refuse", "false_abstention", "task_success", "pass^3",
            "tokens_per_request", "llm_calls_per_request", "latency_s",
            "tokens_per_task", "llm_calls_per_task", "latency_task_s", "errors"]
    lines = ["| level | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for s in summaries:
        lines.append(f"| {s['name']} | " + " | ".join(fmt(s[c]) for c in cols) + " |")

    from src.llm import provider_info
    info = provider_info()
    p_in = float(os.getenv("REFERENCE_PRICE_IN", "0.10"))
    p_out = float(os.getenv("REFERENCE_PRICE_OUT", "0.50"))
    ref = os.getenv("REFERENCE_MODEL", "gpt-6-luna")
    cost_lines = ["| level | tokens in | tokens out | projected cost (USD) |", "|---|---|---|---|"]
    for s in summaries:
        cost = (s["total_tokens_in"] * p_in + s["total_tokens_out"] * p_out) / 1e6
        s["projected_cost_usd"] = round(cost, 4)
        cost_lines.append(f"| {s['name']} | {s['total_tokens_in']} | {s['total_tokens_out']} | {cost:.4f} |")
    header = (f"# Results\n\n"
              f"- Model that produced these numbers: `{info['model']}` (endpoint `{info['endpoint']}`, "
              f"reasoning effort `{info['reasoning_effort']}`)\n"
              f"- Run date: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
    footer = (f"\n## Measured tokens and projected cost\n\n"
              f"Tokens are measured on this run. The cost is a projection: measured tokens x the "
              f"{ref} price ({p_in:.2f} / {p_out:.2f} USD per million tokens in / out).\n\n"
              + "\n".join(cost_lines) + "\n")
    (RESULTS / "results.md").write_text(header + "\n".join(lines) + "\n" + footer, encoding="utf-8")
    (RESULTS / "results.json").write_text(json.dumps({"provider": info, "levels": summaries}, indent=2),
                                          encoding="utf-8")
    print("\n" + "\n".join(lines) + "\n" + footer)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=sorted(LEVELS))
    ap.add_argument("--limit", type=int, default=None, help="only the first N cases (debug)")
    ap.add_argument("--ids", nargs="+", default=None, help="only these case ids")
    ap.add_argument("--judge", action="store_true", help="also grade in_docs answers with the LLM judge")
    ap.add_argument("--trials", type=int, default=3, help="runs per multi-step task (pass^3 needs 3)")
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
        summaries.append(summarize(level, run_level(level, tests, args.judge, args.trials)))
    write_table(summaries)


if __name__ == "__main__":
    main()
