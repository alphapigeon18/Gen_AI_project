"""Calibrate the LLM judge on 20 hand-labelled answers (required by the subject).

    python eval/judge_calibration.py sample --level 1      # 1. pick 20 answers -> eval/judge_labels.jsonl
    # 2. a human opens eval/judge_labels.jsonl and sets "human_correct": true / false on every line
    python eval/judge_calibration.py score                 # 3. judge vs human: agreement, Cohen's kappa

The sample mixes answers that the key-fact rule marks right and wrong (10 + 10 when possible),
with a fixed seed. The judge is trusted for the results table only if its agreement with the
humans is high (we use kappa >= 0.6, "substantial"); otherwise report the rule-based exactness.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.metrics import load_tests  # noqa: E402

LABELS = ROOT / "eval" / "judge_labels.jsonl"
OUT = ROOT / "eval" / "results" / "judge_calibration.md"


def sample(level: int, n: int, seed: int) -> None:
    rows = [json.loads(l) for l in (ROOT / "eval" / "results" / f"results_level{level}.jsonl").open(encoding="utf-8")]
    rows = [r for r in rows if r["type"] == "in_docs" and r["status"] == "answered"]
    refs = {t["id"]: t["reference_answer"] for t in load_tests()}
    rng = random.Random(seed)
    good = [r for r in rows if r.get("exact_rules")]
    bad = [r for r in rows if not r.get("exact_rules")]
    rng.shuffle(good)
    rng.shuffle(bad)
    k = min(len(bad), n // 2)
    picked = bad[:k] + good[: n - k]
    if len(picked) < n:  # not enough answered in_docs answers at this level
        print(f"only {len(picked)} answers available at level {level}")
    with LABELS.open("w", encoding="utf-8") as f:
        for r in picked:
            f.write(json.dumps({"id": r["id"], "level": level, "question": r["question"],
                                "reference": refs[r["id"]], "answer": r["answer"],
                                "rule_correct": r.get("exact_rules"), "human_correct": None},
                               ensure_ascii=False) + "\n")
    print(f"{len(picked)} cases written to {LABELS}: fill in human_correct (true/false), then run `score`.")


def kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def score() -> None:
    from eval.eval import judge
    cases = [json.loads(l) for l in LABELS.open(encoding="utf-8") if l.strip()]
    missing = [c["id"] for c in cases if c["human_correct"] is None]
    if missing:
        sys.exit(f"human_correct is missing for {missing}: label them first.")
    human, judged, rule, lines = [], [], [], []
    for c in cases:
        v = judge(c["question"], c["reference"], c["answer"])
        human.append(bool(c["human_correct"]))
        judged.append(bool(v.get("correct")))
        rule.append(bool(c["rule_correct"]))
        lines.append(f"| {c['id']} | {c['human_correct']} | {v.get('correct')} | {c['rule_correct']} | {v.get('reason', '')[:90]} |")
    n = len(cases)
    agree_j = sum(h == j for h, j in zip(human, judged)) / n
    agree_r = sum(h == r for h, r in zip(human, rule)) / n
    report = [f"# LLM judge calibration ({n} hand-labelled answers)", "",
              "| | agreement with humans | Cohen's kappa |", "|---|---|---|",
              f"| LLM judge | {agree_j:.2f} | {kappa(human, judged):.2f} |",
              f"| key-fact rule | {agree_r:.2f} | {kappa(human, rule):.2f} |", "",
              "| id | human | judge | rule | judge reason |", "|---|---|---|---|---|", *lines]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report[:6]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--level", type=int, default=1)
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--seed", type=int, default=0)
    sub.add_parser("score")
    args = ap.parse_args()
    sample(args.level, args.n, args.seed) if args.cmd == "sample" else score()
