"""Level 1: Retrieval-Augmented Generation with cited sources and abstention.

    python -m src.rag.rag "When is a player offside?"

Pipeline
  1. retrieve   top-k chunks (hybrid dense e5 + BM25, RRF fusion; src/rag/index.py)
  2. gate       if the best dense similarity is below RAG_MIN_SCORE, the question is far
                from the whole corpus: refuse as out of scope WITHOUT calling the LLM
                (saves tokens). Measured in eval/retrieval_ablation.py: e5 cosines are
                compressed, answerable questions score 0.84-0.93, in-domain questions
                whose answer is absent 0.83-0.86 (too close to separate by a threshold,
                so the LLM decides those), off-topic ones ~0.79. 0.80 keeps 100% of
                the answerable questions.
  3. generate   the model sees the numbered excerpts [S1]..[Sk] and must cite one for
                every claim; if the excerpts do not contain the answer it must reply
                [ABSTAIN] (second abstention barrier, semantic this time).
  4. check      citations are parsed by code: only the cited excerpts are returned as
                `sources`; an answer without any valid citation is flagged
                (trace: "uncited") -> fidelity metric in eval.py.

Settings (.env, optional): RAG_TOP_K (5), RAG_MODE (hybrid|dense|bm25), RAG_MIN_SCORE.
"""

from __future__ import annotations

import os
import re
import sys
import time

from src.common import MARKER_INSTRUCTIONS, parse_status
from src.llm import add_usage, chat, empty_usage
from src.rag.index import get_index

LEVEL = 1
TOP_K = int(os.getenv("RAG_TOP_K", "5"))
MODE = os.getenv("RAG_MODE", "hybrid")
# e5 cosine similarities are compressed (~0.75-0.93): an off-topic question still scores
# ~0.79. Value calibrated in eval/retrieval_ablation.py (see eval/results/).
MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.80"))

SYSTEM_PROMPT = f"""You are Football Analyst, an assistant that answers questions about the IFAB
Laws of the Game 2026/27 and the StatsBomb Open Data documentation.

You receive numbered excerpts [S1], [S2]... retrieved from these documents.
Rules:
- Use ONLY the excerpts. Do not add facts from your own memory, even if you think they are true.
- Cite the excerpt(s) supporting each sentence with their tag, e.g. "... 9.15 m [S2]."
  Never cite an excerpt that does not support the sentence.
- If the excerpts do not contain the answer (even partially relevant ones), use [ABSTAIN]:
  an abstention is better than a guess.
- Answer in the language of the question, in at most 120 words. Quote the numbers exactly.

{MARKER_INSTRUCTIONS}
"""

CITATION_RE = re.compile(r"\[S(\d+)\]")


def format_context(hits: list[dict]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        pages = f", p. {', '.join(map(str, h['pages']))}" if h.get("pages") else ""
        blocks.append(f"[S{i}] ({h['source']}{pages})\n{h['text']}")
    return "\n\n".join(blocks)


def _public_source(h: dict, tag: int) -> dict:
    return {"tag": f"S{tag}", "id": h["id"], "source": h["source"], "doc": h["doc"],
            "section": h["section"], "subsection": h.get("subsection", ""), "pages": h["pages"],
            "score": h["score"], "dense_score": h.get("dense_score"), "text": h["text"]}


def warmup() -> None:
    """Load the index and the encoder once, so that the measured latency is the per-query
    cost (query encoding + search + LLM), not the one-time model loading (~20 s)."""
    get_index().search("warm-up", k=1)


def retrieve(question: str, k: int = TOP_K, mode: str = MODE) -> list[dict]:
    return get_index().search(question, k=k, mode=mode)


def answer(question: str, k: int = TOP_K, mode: str = MODE, min_score: float = MIN_SCORE,
           **llm_kwargs) -> dict:
    t0 = time.perf_counter()
    usage = empty_usage()
    hits = retrieve(question, k, mode)
    t_retrieval = time.perf_counter() - t0
    trace = [{"step": "retrieve", "mode": mode, "k": k, "latency": round(t_retrieval, 3),
              "hits": [{"id": h["id"], "pages": h["pages"], "score": h["score"],
                        "dense_score": h.get("dense_score")} for h in hits]}]
    best = max((h["dense_score"] for h in hits if h.get("dense_score") is not None), default=0.0)

    result = {"level": LEVEL, "question": question, "retrieved": [h["id"] for h in hits],
              "retrieved_pages": [{"doc": h["doc"], "pages": h["pages"]} for h in hits]}

    if best < min_score:
        trace.append({"step": "gate", "decision": "refuse", "best_dense_score": best,
                      "threshold": min_score})
        result.update(answer="This question does not seem to be about the Laws of the Game or "
                             "StatsBomb football data, which are the only topics I can answer.",
                      status="refused", sources=[], tokens=usage,
                      latency=round(time.perf_counter() - t0, 3), trace=trace)
        return result

    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Excerpts:\n\n{format_context(hits)}\n\nQuestion: {question}"}]
    r = chat(messages, **llm_kwargs)
    add_usage(usage, r)
    status, text = parse_status(r["text"])

    cited = sorted({int(n) for n in CITATION_RE.findall(text) if 1 <= int(n) <= len(hits)})
    sources = [_public_source(hits[n - 1], n) for n in cited]
    trace.append({"step": "llm", "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"],
                  "latency": r["latency"], "cached": r["cached"], "status": status,
                  "cited": [f"S{n}" for n in cited],
                  "uncited": status == "answered" and not cited})

    result.update(answer=text, status=status, sources=sources, tokens=usage,
                  latency=round(time.perf_counter() - t0, 3), trace=trace)
    return result


if __name__ == "__main__":
    import json
    out = answer(" ".join(sys.argv[1:]) or "When is a player in an offside position?")
    for s in out["sources"]:
        s["text"] = s["text"][:120] + "..."
    print(json.dumps(out, ensure_ascii=False, indent=2))
