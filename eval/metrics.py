"""Metrics shared by eval.py and retrieval_ablation.py (pure Python, no framework).

Retrieval (levels with a retriever):
  * a retrieved chunk is RELEVANT if it comes from a gold document and shares at least
    one page with the gold pages (gold is page-based, so it does not depend on how the
    corpus is chunked: we can compare chunkings fairly);
  * Recall@k = share of questions with at least one relevant chunk in the top k;
  * MRR      = mean of 1 / rank of the first relevant chunk (0 if none in the list).
Answers:
  * exactness (rules): every group of `key_facts` must appear in the answer
    (a group is a list of accepted alternatives, case-insensitive substring);
  * status accuracy: the status (answered / abstained / clarify / refused) is one of
    `expected_status` -> gives the abstention rate on "absent" cases and the
    clarification / refusal rate on "ambiguous" / "off_topic" cases.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

EVAL_DIR = Path(__file__).resolve().parent
TESTS_PATH = EVAL_DIR / "tests.jsonl"


def load_tests(path: Path = TESTS_PATH, types: set[str] | None = None) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        tests = [json.loads(line) for line in f if line.strip()]
    return [t for t in tests if types is None or t["type"] in types]


def is_relevant(chunk: dict, gold: list[dict]) -> bool:
    for g in gold:
        if chunk["doc"] != g["doc"]:
            continue
        if not g.get("pages") or set(chunk.get("pages") or []) & set(g["pages"]):
            return True
    return False


def first_relevant_rank(retrieved: list[dict], gold: list[dict]) -> int | None:
    for rank, chunk in enumerate(retrieved, start=1):
        if is_relevant(chunk, gold):
            return rank
    return None


def recall_at_k(ranks: list[int | None], k: int = 5) -> float:
    return mean(1.0 if r is not None and r <= k else 0.0 for r in ranks) if ranks else 0.0


def mrr(ranks: list[int | None]) -> float:
    return mean(1.0 / r if r else 0.0 for r in ranks) if ranks else 0.0


def key_facts_ok(answer: str, key_facts: list[list[str]]) -> bool:
    text = answer.lower()
    return all(any(alt.lower() in text for alt in group) for group in key_facts)


def status_ok(status: str, expected: list[str]) -> bool:
    return status in expected
