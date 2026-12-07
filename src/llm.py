"""Single entry point for every LLM call of the project (levels 0-3 and the LLM judge).

    from src.llm import chat
    r = chat([{"role": "system", "content": "..."}, {"role": "user", "content": "..."}])
    r["text"], r["tokens_in"], r["tokens_out"], r["latency"], r["cached"]

* Model and key come from .env (OPENAI_MODEL, OPENAI_API_KEY), never hard-coded.
* Every call is measured: prompt / completion tokens and wall-clock latency.
  That is the "cost" column of the results table.
* Disk cache (LLM_CACHE_DIR, default .cache/llm): the same request (model +
  messages + tools + params) is answered from disk, for free. Saves the shared key
  while debugging; set LLM_CACHE=0 to disable (e.g. for pass^3, where the three
  attempts must be real independent calls -> pass `cache=False`).
  A cached answer reports latency=0 and the original token counts.
* `tools` / `tool_choice` are passed through untouched so the agent (level 2)
  can use the same function; the raw assistant message is returned in "message".
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]

_client = None


def model_name() -> str:
    return os.getenv("OPENAI_MODEL", "gpt-6-luna")


def _get_client():
    global _client
    if _client is None:
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is missing: copy .env.example to .env and fill it in.")
        from openai import OpenAI
        _client = OpenAI()
    return _client


def _cache_dir() -> Path:
    return ROOT / os.getenv("LLM_CACHE_DIR", ".cache/llm")


def _cache_key(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def chat(messages: list[dict], *, temperature: float = 0.0, max_tokens: int | None = 800,
         tools: list[dict] | None = None, tool_choice: Any = None,
         response_format: dict | None = None, cache: bool | None = None,
         model: str | None = None) -> dict:
    """Call the chat model once. Returns
    {text, message, tool_calls, tokens_in, tokens_out, latency, cached, model}.
    """
    model = model or model_name()
    payload: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature}
    if max_tokens is not None:
        payload["max_completion_tokens"] = max_tokens
    if tools:
        payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
    if response_format:
        payload["response_format"] = response_format

    use_cache = cache if cache is not None else os.getenv("LLM_CACHE", "1") != "0"
    path = _cache_dir() / f"{_cache_key(payload)}.json"
    if use_cache and path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
        result.update(cached=True, latency=0.0)
        return result

    client = _get_client()
    t0 = time.perf_counter()
    try:
        resp = client.chat.completions.create(**payload)
    except Exception as exc:  # some models reject temperature != default: retry without it
        if "temperature" in str(exc).lower():
            payload.pop("temperature", None)
            resp = client.chat.completions.create(**payload)
        else:
            raise
    latency = time.perf_counter() - t0

    msg = resp.choices[0].message
    usage = resp.usage
    result = {
        "text": msg.content or "",
        "message": msg.model_dump(exclude_none=True),
        "tool_calls": [tc.model_dump() for tc in (msg.tool_calls or [])],
        "tokens_in": getattr(usage, "prompt_tokens", 0) or 0,
        "tokens_out": getattr(usage, "completion_tokens", 0) or 0,
        "latency": round(latency, 3),
        "cached": False,
        "model": model,
    }
    if use_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


def empty_usage() -> dict:
    return {"tokens_in": 0, "tokens_out": 0, "llm_calls": 0}


def add_usage(acc: dict, r: dict) -> dict:
    acc["tokens_in"] += r["tokens_in"]
    acc["tokens_out"] += r["tokens_out"]
    acc["llm_calls"] += 1
    return acc
