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
* Any OpenAI-compatible endpoint works: set OPENAI_BASE_URL in .env (read by the
  openai SDK) together with OPENAI_MODEL. Free tiers are rate-limited, so calls are
  retried with backoff on 429 / 5xx / network errors (LLM_MAX_RETRIES), and
  LLM_MIN_INTERVAL spaces consecutive calls (seconds) to stay under a requests-per-minute
  quota. Latency is measured on the successful attempt only: waiting is not model cost.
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
        # An empty OPENAI_BASE_URL= line in .env would make the SDK call an empty URL
        # (connection error): treat it as unset, i.e. the default OpenAI endpoint.
        if not os.getenv("OPENAI_BASE_URL", "").strip():
            os.environ.pop("OPENAI_BASE_URL", None)
        from openai import OpenAI
        _client = OpenAI()
    return _client


def _cache_dir() -> Path:
    return ROOT / os.getenv("LLM_CACHE_DIR", ".cache/llm")


def reasoning_effort() -> str:
    """LLM_REASONING_EFFORT (default "none"). gpt-6-luna refuses function tools on
    /v1/chat/completions unless reasoning_effort is "none", so the agent (level 2) needs it;
    it is applied to every level so the comparison between levels stays fair.
    Set LLM_REASONING_EFFORT= (empty) to omit the parameter (endpoints that do not know it)."""
    return os.getenv("LLM_REASONING_EFFORT", "none").strip()


def provider_info() -> dict:
    """Model and endpoint host actually used: written next to every results table."""
    base = os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    host = base.split("://", 1)[-1].split("/", 1)[0]
    return {"model": model_name(), "endpoint": host, "reasoning_effort": reasoning_effort() or "default"}


_last_call = 0.0
_RETRYABLE = ("RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError")


def _retry_after(exc: Exception) -> float | None:
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        return None


def _create(client, payload: dict):
    """One completion with retries. Returns (response, latency of the successful attempt)."""
    global _last_call
    max_retries = int(os.getenv("LLM_MAX_RETRIES", "6"))
    min_interval = float(os.getenv("LLM_MIN_INTERVAL", "0"))
    attempt = 0
    while True:
        wait = min_interval - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(**payload)
            return resp, time.perf_counter() - t0
        except Exception as exc:
            msg = str(exc).lower()
            # parameters some models / compatible endpoints reject: adapt once and retry now
            if "temperature" in msg and "temperature" in payload:
                payload.pop("temperature")
                continue
            if "reasoning_effort" in msg and "unrecognized" in msg and "reasoning_effort" in payload:
                payload.pop("reasoning_effort")  # endpoint that does not know the parameter
                continue
            if "max_completion_tokens" in msg and "max_completion_tokens" in payload:
                payload["max_tokens"] = payload.pop("max_completion_tokens")
                continue
            if type(exc).__name__ not in _RETRYABLE or attempt >= max_retries:
                raise
            delay = _retry_after(exc) or min(60.0, 2.0 * 2 ** attempt)
            attempt += 1
            print(f"[llm] {type(exc).__name__}, retry {attempt}/{max_retries} in {delay:.0f}s",
                  flush=True)
            time.sleep(delay)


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
    effort = reasoning_effort()
    if effort:  # same value for every level, so that levels stay comparable
        payload["reasoning_effort"] = effort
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

    resp, latency = _create(_get_client(), dict(payload))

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
