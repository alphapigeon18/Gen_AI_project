"""Offline tests (no API key): markers, metrics, and the level 0 / level 1 contract with a fake LLM.

    python -m pytest tests -q
"""

from __future__ import annotations

import pytest

import src.llm as llm
from eval.metrics import first_relevant_rank, key_facts_ok, mrr, recall_at_k
from src.common import parse_status


def fake_chat(messages, **kwargs):
    user = messages[-1]["content"]
    text = "9.15 m from the ball [S1]." if "Excerpts" in user else "[ABSTAIN] I am not sure."
    return {"text": text, "message": {}, "tool_calls": [], "tokens_in": 100, "tokens_out": 10,
            "latency": 0.01, "cached": False, "model": "fake"}


def test_parse_status():
    assert parse_status("[ABSTAIN] no idea") == ("abstained", "no idea")
    assert parse_status("**[CLARIFY]** which restart?")[0] == "clarify"
    assert parse_status("[OUT_OF_SCOPE] sorry")[0] == "refused"
    assert parse_status("Law 11 says ...")[0] == "answered"


def test_metrics():
    gold = [{"doc": "a.pdf", "pages": [10]}]
    hits = [{"doc": "a.pdf", "pages": [3]}, {"doc": "a.pdf", "pages": [9, 10]}]
    assert first_relevant_rank(hits, gold) == 2
    assert recall_at_k([2, None], 5) == 0.5 and recall_at_k([2], 1) == 0.0
    assert mrr([2, None]) == 0.25
    assert key_facts_ok("Between 68 and 70 cm", [["68"], ["70"]])
    assert not key_facts_ok("70 cm", [["68"], ["70"]])


def test_level0_contract(monkeypatch):
    from src.level0 import level0
    monkeypatch.setattr(level0, "chat", fake_chat)
    out = level0.answer("How long is a half?")
    assert out["status"] == "abstained" and out["sources"] == []
    assert out["tokens"]["llm_calls"] == 1 and set(out) >= {"answer", "sources", "tokens", "latency", "trace"}


@pytest.mark.skipif(not (llm.ROOT / "data" / "processed" / "corpus" / "chunks.jsonl").exists(),
                    reason="corpus not built: put the IFAB PDF in data/raw/, then python -m src.rag.build_corpus")
def test_level1_cites_and_gates(monkeypatch):
    from src.rag import rag
    monkeypatch.setattr(rag, "chat", fake_chat)
    out = rag.answer("How far must opponents be at a kick-off?")
    assert out["status"] == "answered" and out["sources"][0]["tag"] == "S1"
    gated = rag.answer("Can you give me a recipe for a chocolate cake?", min_score=0.99)
    assert gated["status"] == "refused" and gated["tokens"]["llm_calls"] == 0


def test_llm_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path))
    calls = []

    class FakeResp:
        class _Msg:
            content, tool_calls = "hello", None
            def model_dump(self, **_): return {"role": "assistant", "content": "hello"}
        choices = [type("C", (), {"message": _Msg()})()]
        usage = type("U", (), {"prompt_tokens": 5, "completion_tokens": 1})()

    class FakeClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    calls.append(kw)
                    return FakeResp()

    monkeypatch.setattr(llm, "_client", FakeClient())
    r1 = llm.chat([{"role": "user", "content": "hi"}])
    r2 = llm.chat([{"role": "user", "content": "hi"}])
    assert len(calls) == 1 and not r1["cached"] and r2["cached"] and r2["tokens_in"] == 5
