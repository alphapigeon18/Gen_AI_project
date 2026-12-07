"""Level 0: the LLM alone with a careful prompt. The baseline every other level must beat.

    python -m src.level0.level0 "How long is a half?"
"""

from __future__ import annotations

import sys
import time

from src.common import parse_status
from src.level0.prompt import SYSTEM_PROMPT
from src.llm import add_usage, chat, empty_usage

LEVEL = 0


def answer(question: str, **llm_kwargs) -> dict:
    t0 = time.perf_counter()
    r = chat([{"role": "system", "content": SYSTEM_PROMPT},
              {"role": "user", "content": question}], **llm_kwargs)
    status, text = parse_status(r["text"])
    return {
        "level": LEVEL,
        "question": question,
        "answer": text,
        "status": status,
        "sources": [],
        "tokens": add_usage(empty_usage(), r),
        "latency": round(time.perf_counter() - t0, 3),
        "trace": [{"step": "llm", "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"],
                   "latency": r["latency"], "cached": r["cached"]}],
    }


if __name__ == "__main__":
    import json
    print(json.dumps(answer(" ".join(sys.argv[1:]) or "How long does a half last?"),
                     ensure_ascii=False, indent=2))
