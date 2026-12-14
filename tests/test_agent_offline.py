"""Offline tests of level 2 (agent loop) and level 3 (ReWOO) with a SCRIPTED fake LLM:
no API key, deterministic. They check the parts written without a framework:
the bounded loop, tool errors sent back, business rules, confirmation of the
irreversible action, and the final-state checks of the tasks.

    python -m pytest tests -q
"""

from __future__ import annotations

import json

import pytest

from eval.task_checks import CHECKS, published
from src.agent import agent, tools
from src.extension import rewoo

FINAL = 3943043  # Spain - England
SEMI_ESP = 3942752


def _call(i, name, **args):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _resp(text="", calls=()):
    return {"text": text, "message": {}, "tool_calls": list(calls), "tokens_in": 1000,
            "tokens_out": 50, "latency": 0.01, "cached": False, "model": "fake"}


class Script:
    """Fake chat(): returns the scripted responses in order, records what the model saw."""
    def __init__(self, *responses):
        self.responses, self.seen = list(responses), []

    def __call__(self, messages, **kw):
        self.seen.append(messages)
        return self.responses.pop(0)


REPORT = ("## Spain vs England - Euro 2024 final preview\n\nSpain beat France 2-1 in their semi-final "
          "with 6 shots and an xG of 0.42, while England beat the Netherlands 2-1 with an xG of 1.24. "
          "Spain dominate possession; England rely on transitions and set pieces. Key players: "
          "Lamine Yamal, Dani Olmo, Harry Kane, Bukayo Saka.")


def _publish_script():
    return Script(
        _resp(calls=[_call(1, "find_matches", stage="Final"), _call(2, "team_stats", match_id=SEMI_ESP),
                     _call(3, "team_stats", match_id=3942819, team="England")]),
        _resp(calls=[_call(4, "make_chart", match_id=SEMI_ESP, kind="shot_map", team="Spain")]),
        _resp(calls=[_call(5, "publish_report", match_id=FINAL, title="Final preview: Spain vs England",
                           content=REPORT, chart_paths=["charts/shot_map_3942752_Spain.png"])]),
        _resp("The report is published."))


def test_agent_publishes_only_after_confirmation(monkeypatch, tmp_path):
    monkeypatch.setattr(agent, "chat", _publish_script())
    state = agent.start("Publish a pre-match report for the final", workspace=tmp_path)
    assert state["status"] == "needs_confirmation" and published(tmp_path) == []
    state = agent.resume(state, approved=True)
    out = agent.to_result(state)
    assert out["status"] == "answered" and len(published(tmp_path)) == 1
    ok, why = CHECKS["publish_final_preview"](out, tmp_path, {})
    assert ok, why
    steps = [s["step"] for s in out["trace"]]
    assert "confirmation_requested" in steps and "confirmation" in steps


def test_agent_declined_publication(monkeypatch, tmp_path):
    monkeypatch.setattr(agent, "chat", _publish_script())
    out = agent.answer("Publish ...", workspace=tmp_path, confirm=lambda p: False)
    assert published(tmp_path) == [] and out["confirmations"] == [{"tool": "publish_report", "approved": False}]
    assert CHECKS["declined_publication"](out, tmp_path, {})[0]


def test_business_rules_block_before_confirmation(monkeypatch, tmp_path):
    script = Script(
        _resp(calls=[_call(1, "publish_report", match_id=FINAL, title="Final", content="too short")]),
        _resp(calls=[_call(2, "publish_report", match_id=123, title="Italy vs Brazil", content=REPORT)]),
        _resp("[ABSTAIN] This match does not exist in Euro 2024."))
    monkeypatch.setattr(agent, "chat", script)
    asked = []
    out = agent.answer("Publish Italy vs Brazil", workspace=tmp_path, confirm=lambda p: asked.append(p) or True)
    assert asked == [] and published(tmp_path) == [] and out["status"] == "abstained"
    errors = [m["content"] for m in script.seen[-1] if m["role"] == "tool"]
    assert "business rules" in errors[0] and "Unknown match_id" in errors[1]


def test_tool_errors_go_back_to_the_model(monkeypatch, tmp_path):
    script = Script(_resp(calls=[_call(1, "team_stats", match_id=FINAL, team="Italy"),
                                 {"id": "c2", "type": "function", "function": {"name": "nope", "arguments": "{"}}]),
                    _resp("Spain had 16 shots."))
    monkeypatch.setattr(agent, "chat", script)
    out = agent.answer("Spain shots in the final?", workspace=tmp_path)
    tool_msgs = [m for m in script.seen[1] if m["role"] == "tool"]
    assert len(tool_msgs) == 2 and all("error" in m["content"] for m in tool_msgs)
    assert out["status"] == "answered"


def test_loop_is_bounded(monkeypatch, tmp_path):
    loop = [_resp(calls=[_call(i, "find_matches", team="Spain")]) for i in range(50)]
    monkeypatch.setattr(agent, "chat", Script(*loop))
    monkeypatch.setattr(agent, "MAX_STEPS", 4)
    out = agent.answer("loop forever", workspace=tmp_path)
    assert out["tokens"]["llm_calls"] == 4 and out["status"] == "abstained"
    monkeypatch.setattr(agent, "MAX_STEPS", 50)
    monkeypatch.setattr(agent, "MAX_TOKENS", 2500)   # 1050 tokens per fake call
    out = agent.answer("loop forever", workspace=tmp_path)
    assert out["tokens"]["llm_calls"] == 3 and out["trace"][-1]["reason"] == "max_tokens"


def test_publish_needs_confirmation_even_if_called_directly(tmp_path):
    ctx = tools.new_context(tmp_path)
    tools.run_tool(ctx, "team_stats", {"match_id": FINAL})
    r = tools.run_tool(ctx, "publish_report", {"match_id": FINAL, "title": "Final", "content": REPORT,
                                               "_confirmed": True})
    assert "confirmation" in r["error"] and published(tmp_path) == []


def test_tools_on_real_data(tmp_path):
    ctx = tools.new_context(tmp_path)
    goals = tools.query_events(ctx, FINAL, event_type="Shot", outcome="Goal")
    assert [e["player"] for e in goals["events"]] == ["Nico Williams", "Cole Palmer", "Mikel Oyarzabal"]
    st = tools.team_stats(ctx, FINAL)["teams"]
    assert st["Spain"]["goals_from_shots"] == 2 and st["England"]["goals_from_shots"] == 1
    assert tools.find_matches(ctx, team="spain", opponent="England")["count"] == 1


@pytest.mark.parametrize("approve", [True, False])
def test_rewoo_plan_parallel_and_confirm(monkeypatch, tmp_path, approve):
    plan = {"plan": [
        {"id": "E1", "tool": "find_matches", "args": {"stage": "Final"}},
        {"id": "E2", "tool": "team_stats", "args": {"match_id": "#E1.matches[0].match_id"}},
        {"id": "E3", "tool": "team_stats", "args": {"match_id": SEMI_ESP, "team": "Spain"}},
        {"id": "E4", "tool": "make_chart", "args": {"match_id": SEMI_ESP, "kind": "shot_map", "team": "Spain"}}],
        "publish": True}
    solve = {"answer": "Here is the report.", "report": {
        "match_id": FINAL, "title": "Final preview", "content": REPORT,
        "chart_paths": ["charts/shot_map_3942752_Spain.png"]}}
    monkeypatch.setattr(rewoo, "chat", Script(_resp(json.dumps(plan)), _resp(json.dumps(solve))))
    out = rewoo.answer("Publish a final preview", workspace=tmp_path, confirm=lambda p: approve)
    waves = {s["id"]: s["wave"] for s in out["trace"] if s["step"] == "tool"}
    assert waves == {"E1": 1, "E3": 1, "E4": 1, "E2": 2}           # E2 waits for E1
    assert out["tokens"]["llm_calls"] == 2
    assert len(published(tmp_path)) == (1 if approve else 0)
    if approve:
        assert CHECKS["publish_final_preview"](out, tmp_path, {})[0]


def test_rewoo_replans_once_on_error(monkeypatch, tmp_path):
    bad = {"plan": [{"id": "E1", "tool": "team_stats", "args": {"match_id": 1}}], "publish": False}
    fix = {"plan": [{"id": "E2", "tool": "team_stats", "args": {"match_id": FINAL}}]}
    monkeypatch.setattr(rewoo, "chat", Script(_resp(json.dumps(bad)), _resp(json.dumps(fix)),
                                              _resp(json.dumps({"answer": "Spain had 16 shots."}))))
    out = rewoo.answer("Spain shots in the final?", workspace=tmp_path)
    assert out["tokens"]["llm_calls"] == 3 and out["status"] == "answered"
