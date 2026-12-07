"""Search index for the RAG: local embeddings (dense) + BM25 (lexical), fused by RRF.

    python -m src.rag.index            # (re)build the index from chunks.jsonl
    python -m src.rag.index "When is a player offside?"   # quick search test

Choices (see eval/retrieval_ablation.py for the measurements):
  * Embedding model: EMBEDDING_MODEL from .env (intfloat/multilingual-e5-small).
    Small (118M params, 384 dims), runs on CPU, multilingual so a question asked
    in French still finds the English Laws. e5 expects the prefixes
    "query: " for questions and "passage: " for chunks.
  * Vectors are L2-normalised: cosine similarity = dot product.
  * BM25 (rank_bm25.BM25Okapi) catches exact terms the embeddings blur:
    numbers ("Law 11", "9.15 m"), jargon ("DOGSO", "freeze_frame").
  * Hybrid = Reciprocal Rank Fusion: score(d) = sum over rankers 1 / (k + rank).
    RRF needs no score normalisation between the two very different scales.
Corpus vectors are computed once and cached on disk (data/processed/index/);
the cache is rebuilt automatically when chunks.jsonl changes.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi

from src.rag.build_corpus import OUT_DIR as CORPUS_DIR, load_chunks

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]
INDEX_DIR = ROOT / "data" / "processed" / "index"
DEFAULT_MODEL = "intfloat/multilingual-e5-small"
RRF_K = 60

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.'’][a-z0-9]+)*")
STOPWORDS = set("""a an the of to in on at by for from with and or is are was were be been
it its this that these those as if when what which who whom how why do does did can could
may might must shall should will would there their they them he she his her i you we our""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def embedding_model_name() -> str:
    return os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL)


@lru_cache(maxsize=2)
def get_encoder(name: str | None = None):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name or embedding_model_name(), device="cpu")


def _prefixes(model_name: str) -> tuple[str, str]:
    """e5 models are trained with 'query: ' / 'passage: ' prefixes; others use none."""
    return ("query: ", "passage: ") if "e5" in model_name.lower() else ("", "")


class HybridIndex:
    def __init__(self, chunks: list[dict], vectors: np.ndarray, model_name: str):
        self.chunks = chunks
        self.vectors = vectors
        self.model_name = model_name
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    # ---------------------------------------------------------------- build --
    @classmethod
    def build(cls, chunks: list[dict] | None = None, model_name: str | None = None,
              cache: bool = True) -> "HybridIndex":
        chunks = chunks if chunks is not None else load_chunks()
        model_name = model_name or embedding_model_name()
        digest = hashlib.sha1((model_name + json.dumps([c["text"] for c in chunks])).encode()).hexdigest()[:12]
        path = INDEX_DIR / f"vectors_{digest}.npy"
        if cache and path.exists():
            vectors = np.load(path)
        else:
            _, p_prefix = _prefixes(model_name)
            enc = get_encoder(model_name)
            vectors = enc.encode([p_prefix + c["text"] for c in chunks], batch_size=32,
                                 normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
            if cache:
                INDEX_DIR.mkdir(parents=True, exist_ok=True)
                np.save(path, vectors)
        return cls(chunks, vectors, model_name)

    # --------------------------------------------------------------- search --
    def dense(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        q_prefix, _ = _prefixes(self.model_name)
        q = get_encoder(self.model_name).encode([q_prefix + query], normalize_embeddings=True)[0]
        scores = self.vectors @ q
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]

    def lexical(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]

    def search(self, query: str, k: int = 5, mode: str = "hybrid", pool: int = 30) -> list[dict]:
        """Return the top-k chunks: [{**chunk, score, dense_score, rank}].

        mode: "dense", "bm25" or "hybrid" (RRF fusion of both).
        `dense_score` (cosine of the query with the chunk, or None if the chunk was
        not in the dense pool) is what the abstention threshold uses: RRF scores
        only reflect ranks, not how well the best chunk actually matches.
        """
        dense = self.dense(query, pool) if mode in ("dense", "hybrid") else []
        lex = self.lexical(query, pool) if mode in ("bm25", "hybrid") else []
        dense_score = dict(dense)
        if mode == "dense":
            ranked = dense
        elif mode == "bm25":
            ranked = lex
        else:
            fused: dict[int, float] = {}
            for ranking in (dense, lex):
                for rank, (i, _) in enumerate(ranking):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
            ranked = sorted(fused.items(), key=lambda x: -x[1])
        out = []
        for rank, (i, score) in enumerate(ranked[:k], start=1):
            out.append({**self.chunks[i], "score": round(score, 5),
                        "dense_score": round(dense_score[i], 4) if i in dense_score else None,
                        "rank": rank})
        return out


@lru_cache(maxsize=1)
def get_index() -> HybridIndex:
    """Shared index for the whole process (built or loaded from cache once)."""
    return HybridIndex.build()


def main() -> None:
    t = time.perf_counter()
    index = get_index()
    print(f"{len(index.chunks)} chunks, vectors {index.vectors.shape}, "
          f"model {index.model_name}, ready in {time.perf_counter() - t:.1f}s")
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        for mode in ("dense", "bm25", "hybrid"):
            print(f"\n--- {mode}")
            for hit in index.search(query, k=5, mode=mode):
                print(f"{hit['rank']}. [{hit['id']}] p.{hit['pages']} {hit['score']:.4f} "
                      f"{hit['text'][:90]!r}")


if __name__ == "__main__":
    main()
