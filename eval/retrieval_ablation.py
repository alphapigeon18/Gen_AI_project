"""Justify the RAG choices with measurements (no LLM call, no API key needed).

    python eval/retrieval_ablation.py            # full grid (~10 min on CPU, vectors cached)
    python eval/retrieval_ablation.py --quick    # default corpus only, 3 search modes

Measures, on the "in_docs" questions of tests.jsonl:
  1. chunking: structure-aware (Law > sub-section) vs fixed window, chunk size 500/1000/1800
  2. embedding model: multilingual-e5-small vs paraphrase-multilingual-MiniLM-L12-v2
  3. search: dense vs BM25 vs hybrid (RRF)
  -> Recall@1/3/5, MRR, number of chunks, mean query-encoding + search time.
  4. abstention threshold: best dense similarity on answerable questions vs on
     "absent" / "off_topic" ones, and the accuracy of each candidate threshold.
Writes eval/results/retrieval_ablation.md (+ .json).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.metrics import first_relevant_rank, load_tests, mrr, recall_at_k  # noqa: E402
from src.rag.build_corpus import build_corpus  # noqa: E402
from src.rag.index import HybridIndex  # noqa: E402

RESULTS = ROOT / "eval" / "results"
E5 = "intfloat/multilingual-e5-small"
MINILM = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def evaluate(index: HybridIndex, tests: list[dict], mode: str, k: int = 5) -> dict:
    ranks, times = [], []
    for t in tests:
        t0 = time.perf_counter()
        hits = index.search(t["question"], k=k, mode=mode)
        times.append(time.perf_counter() - t0)
        ranks.append(first_relevant_rank(hits, t["gold"]))
    return {"recall@1": recall_at_k(ranks, 1), "recall@3": recall_at_k(ranks, 3),
            "recall@5": recall_at_k(ranks, 5), "mrr": mrr(ranks),
            "search_ms": 1000 * mean(times),
            "missed": [t["id"] for t, r in zip(tests, ranks) if r is None]}


def threshold_study(index: HybridIndex, tests: list[dict]) -> dict:
    def best(q):
        return max(s for _, s in index.dense(q, 5))
    pos = {t["id"]: best(t["question"]) for t in tests if t["type"] == "in_docs"}
    neg = {t["id"]: best(t["question"]) for t in tests if t["type"] in ("absent", "off_topic")}
    rows = []
    for th in [0.76, 0.78, 0.80, 0.81, 0.82, 0.83, 0.84, 0.85]:
        kept = mean(1.0 if s >= th else 0.0 for s in pos.values())
        blocked = mean(1.0 if s < th else 0.0 for s in neg.values())
        rows.append({"threshold": th, "answerable_kept": kept, "absent_blocked": blocked})
    return {"answerable": pos, "absent_or_off_topic": neg, "grid": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    tests = load_tests()
    answerable = [t for t in tests if t["type"] == "in_docs"]
    configs = [("structure", 1000, 150, E5)]
    if not args.quick:
        configs += [("structure", 500, 80, E5), ("structure", 1800, 250, E5),
                    ("fixed", 1000, 150, E5), ("structure", 1000, 150, MINILM)]

    rows, threshold = [], None
    for strategy, size, overlap, model in configs:
        chunks = build_corpus(strategy, size, overlap)
        t0 = time.perf_counter()
        index = HybridIndex.build(chunks, model_name=model)
        build_s = time.perf_counter() - t0
        modes = ("dense", "bm25", "hybrid") if (strategy, size, model) == ("structure", 1000, E5) or args.quick \
            else ("dense", "hybrid")
        for mode in modes:
            m = evaluate(index, answerable, mode)
            rows.append({"chunking": strategy, "size": size, "model": model.split("/")[-1],
                         "mode": mode, "chunks": len(chunks), "index_build_s": round(build_s, 1), **m})
            print(f"{strategy:9s} {size:5d} {model.split('/')[-1]:40s} {mode:6s} "
                  f"R@5={m['recall@5']:.2f} MRR={m['mrr']:.2f} missed={m['missed']}")
        if (strategy, size, model) == ("structure", 1000, E5):
            threshold = threshold_study(index, tests)

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "retrieval_ablation.json").write_text(
        json.dumps({"rows": rows, "threshold": threshold}, indent=2), encoding="utf-8")

    lines = ["# Retrieval ablation", "",
             f"{len(answerable)} answerable questions (type in_docs), relevance = gold document + page.", "",
             "| chunking | size | embedding model | search | chunks | Recall@1 | Recall@3 | Recall@5 | MRR | search (ms) | missed |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['chunking']} | {r['size']} | {r['model']} | {r['mode']} | {r['chunks']} | "
                     f"{r['recall@1']:.2f} | {r['recall@3']:.2f} | {r['recall@5']:.2f} | {r['mrr']:.2f} | "
                     f"{r['search_ms']:.0f} | {', '.join(r['missed']) or '-'} |")
    if threshold:
        lines += ["", "## Abstention threshold (best dense cosine in the top 5, e5-small)", "",
                  "| threshold | answerable questions kept | absent / off-topic blocked |", "|---|---|---|"]
        lines += [f"| {g['threshold']:.2f} | {g['answerable_kept']:.2f} | {g['absent_blocked']:.2f} |"
                  for g in threshold["grid"]]
        lines += ["", "Best dense score per question:", "",
                  "- answerable: " + ", ".join(f"{k} {v:.3f}" for k, v in threshold["answerable"].items()),
                  "- absent / off-topic: " + ", ".join(f"{k} {v:.3f}" for k, v in threshold["absent_or_off_topic"].items())]
    (RESULTS / "retrieval_ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n-> {RESULTS / 'retrieval_ablation.md'}")


if __name__ == "__main__":
    main()
