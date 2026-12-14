"""Level 3 extension: plan-then-execute agent (ReWOO), measured against the level 2 ReAct loop.

    python -m src.extension.rewoo "Compare the xG of Spain and England in the final"

Why: the level 2 loop calls the model once per step and re-sends the whole growing history
every time, so tokens and latency grow roughly quadratically with the number of steps.
ReWOO (Xu et al., 2023) separates
  1. PLANNER  (1 model call)  writes the whole plan as JSON: tool calls E1..En whose arguments
              may reference earlier results ("#E1.matches[0].match_id");
  2. WORKER   (no model call) executes the plan in plain Python; steps whose references are
              resolved run IN PARALLEL (thread pool); a failing step records its error;
  3. SOLVER   (1 model call)  reads the evidence and writes the answer, and the report when the
              user asked for one to be published.
  If some steps failed, the planner gets ONE chance to re-plan with the errors (bounded).
The same tools, the same business rules and the same confirmation of the irreversible action
are reused from level 2: publish_report is checked by code, then the run pauses with
"needs_confirmation" exactly like level 2 (start / resume / answer API).

Measured in eval/eval.py against level 2: LLM calls, tokens, latency, task success, pass^3.
Expected weakness (to check in the traces): no observation between steps, so a plan built on a
wrong guess cannot adapt except through the single re-plan.
"""

from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from src.agent.tools import (EFFECTS, TOOL_SCHEMAS, ToolError, check_report_rules, new_context,
                             run_tool)
from src.common import MARKER_INSTRUCTIONS, parse_status
from src.llm import add_usage, chat, empty_usage

LEVEL = 3
MAX_REPLANS = 1
MAX_PLAN_STEPS = 10
EVIDENCE_CHARS = 5000

_TOOL_DOC = "\n".join(
    f"- {s['function']['name']}({', '.join(s['function']['parameters']['properties'])}): "
    f"{s['function']['description']}"
    for s in TOOL_SCHEMAS if EFFECTS[s["function"]["name"]] != "irreversible")

PLANNER_PROMPT = f"""You are the planner of Football Analyst (IFAB Laws of the Game 2026/27,
StatsBomb documentation, UEFA Euro 2024 StatsBomb data). Write the COMPLETE plan of tool calls
needed to answer the user, without executing anything.

Tools:
{_TOOL_DOC}

Return ONLY a JSON object:
{{"plan": [{{"id": "E1", "tool": "<tool>", "args": {{...}}, "why": "<short>"}}, ...],
  "publish": true|false,
  "direct_answer": null}}
- An argument may reference the result of an earlier step: the string "#E1.matches[0].match_id"
  is replaced by that value (dot = key, [i] = list index). Steps without such references run
  in parallel, so prefer independent steps.
- For rules questions use search_rules. For match questions find the match_id first
  (find_matches) unless you need several matches: then plan one find_matches per match.
- "publish": true only if the user asks to publish a report (the report itself is written later).
- At most {MAX_PLAN_STEPS} steps. If no tool is needed (off-topic, ambiguous), return an empty
  plan and put the reply in "direct_answer", starting with the right marker.

{MARKER_INSTRUCTIONS}"""

SOLVER_PROMPT = f"""You are Football Analyst. You receive the user's request and the EVIDENCE
collected by tools (E1, E2...). Use ONLY the evidence, never your memory. Quote numbers exactly.
Rules excerpts carry tags (S1, S2...): cite them for rule statements, e.g. "... 9.15 m [S2]."
If the evidence does not contain the answer, abstain. StatsBomb minutes start at 0.

Return ONLY a JSON object:
{{"answer": "<reply to the user, language of the question, at most 150 words>",
  "report": null or {{"match_id": <int>, "title": "...", "content": "<Markdown, 200-2000 characters,
             names both teams, based on the evidence>", "chart_paths": [<chart_path from make_chart>]}}}}
Write a "report" only if PUBLISH is requested below; it will be shown to the user for confirmation.

{MARKER_INSTRUCTIONS}  (the marker goes at the start of "answer")"""

REF_RE = re.compile(r"^#(E\d+)((?:\.[A-Za-z_]\w*|\[\d+\])*)$")
PATH_RE = re.compile(r"\.([A-Za-z_]\w*)|\[(\d+)\]")
CITATION_RE = re.compile(r"\[S(\d+)\]")


class RefError(Exception):
    pass


def _refs(value) -> set[str]:
    if isinstance(value, str):
        m = REF_RE.match(value.strip())
        return {m.group(1)} if m else set()
    if isinstance(value, dict):
        return set().union(*(_refs(v) for v in value.values())) if value else set()
    if isinstance(value, list):
        return set().union(*(_refs(v) for v in value)) if value else set()
    return set()


def _resolve(value, evidence: dict):
    if isinstance(value, str):
        m = REF_RE.match(value.strip())
        if not m:
            return value
        sid, path = m.group(1), m.group(2)
        cur = evidence.get(sid)
        if cur is None or (isinstance(cur, dict) and "error" in cur):
            raise RefError(f"{sid} has no usable result")
        for key, idx in PATH_RE.findall(path):
            try:
                cur = cur[key] if key else cur[int(idx)]
            except (KeyError, IndexError, TypeError):
                raise RefError(f"cannot resolve {value!r}")
        return cur
    if isinstance(value, dict):
        return {k: _resolve(v, evidence) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v, evidence) for v in value]
    return value


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        obj = json.loads(m.group(0)) if m else {}
    return obj if isinstance(obj, dict) else {}


def _llm(state: dict, step: str, messages: list[dict]) -> dict:
    r = chat(messages, response_format={"type": "json_object"}, max_tokens=1500, **state["llm_kwargs"])
    add_usage(state["usage"], r)
    state["trace"].append({"step": step, "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"],
                           "latency": r["latency"], "cached": r["cached"]})
    return r


def _execute(state: dict, plan: list[dict]) -> None:
    """Worker: run the plan wave by wave; each wave = steps whose references are resolved."""
    evidence, ctx = state["evidence"], state["ctx"]
    todo = [s for s in plan if s.get("id") and s["id"] not in evidence][:MAX_PLAN_STEPS]
    wave = 0
    while todo:
        ready = [s for s in todo if _refs(s.get("args", {})) <= set(evidence)]
        if not ready:  # circular or unknown references
            for s in todo:
                evidence[s["id"]] = {"error": f"unresolvable references {sorted(_refs(s.get('args', {})))}"}
            break
        wave += 1

        def run(step):
            t0 = time.perf_counter()
            name = step.get("tool")
            if EFFECTS.get(name) == "irreversible":
                return step, {"error": "publish_report cannot be planned; set publish=true"}, 0.0, step.get("args")
            try:
                args = _resolve(step.get("args") or {}, evidence)
                result = run_tool(ctx, name, args)
            except RefError as exc:
                args, result = step.get("args"), {"error": str(exc)}
            return step, result, round(time.perf_counter() - t0, 3), args

        with ThreadPoolExecutor(max_workers=min(4, len(ready))) as pool:
            outs = list(pool.map(run, ready))
        for step, result, latency, args in outs:
            evidence[step["id"]] = result
            state["trace"].append({"step": "tool", "id": step["id"], "wave": wave, "tool": step.get("tool"),
                                   "effect": EFFECTS.get(step.get("tool"), "unknown"), "args": args,
                                   "error": result.get("error"),
                                   "result_chars": len(json.dumps(result, default=str)), "latency": latency})
        todo = [s for s in todo if s["id"] not in evidence]


def _evidence_text(state: dict) -> str:
    parts = []
    for sid, result in state["evidence"].items():
        text = json.dumps(result, ensure_ascii=False, default=str)
        parts.append(f"{sid} = {text[:EVIDENCE_CHARS]}{'...[truncated]' if len(text) > EVIDENCE_CHARS else ''}")
    return "\n".join(parts) or "(no evidence)"


def _finish(state: dict, answer_text: str) -> dict:
    status, clean = parse_status(answer_text or "[ABSTAIN] No answer was produced.")
    by_tag = {s["tag"]: s for s in state["ctx"]["sources"]}
    cited = sorted({f"S{n}" for n in CITATION_RE.findall(clean)} & set(by_tag), key=lambda t: int(t[1:]))
    state.update(status="done", final={"answer": clean, "status": status, "sources": [by_tag[t] for t in cited]})
    state["trace"].append({"step": "final", "status": status, "cited": cited})
    return state


def start(question: str, workspace=None, history: list[dict] | None = None, **llm_kwargs) -> dict:
    t0 = time.perf_counter()
    state = {"level": LEVEL, "question": question, "ctx": new_context(workspace), "usage": empty_usage(),
             "trace": [], "elapsed": 0.0, "status": "running", "pending": None, "evidence": {},
             "llm_kwargs": llm_kwargs, "published": [], "confirmations": [], "answer_text": None}
    try:
        # 1. plan
        r = _llm(state, "plan", [{"role": "system", "content": PLANNER_PROMPT},
                                 *(history or []), {"role": "user", "content": question}])
        plan_obj = _parse_json(r["text"])
        plan = [s for s in plan_obj.get("plan") or [] if isinstance(s, dict)]
        state["trace"][-1]["plan"] = plan
        if not plan and plan_obj.get("direct_answer"):
            return _finish(state, plan_obj["direct_answer"])
        # 2. execute, with at most MAX_REPLANS re-plans on errors
        _execute(state, plan)
        for _ in range(MAX_REPLANS):
            errors = {k: v["error"] for k, v in state["evidence"].items() if isinstance(v, dict) and "error" in v}
            if not errors:
                break
            r = _llm(state, "replan", [
                {"role": "system", "content": PLANNER_PROMPT},
                {"role": "user", "content": question},
                {"role": "assistant", "content": json.dumps(plan_obj, ensure_ascii=False)},
                {"role": "user", "content": "Some steps failed:\n" + json.dumps(errors, ensure_ascii=False)
                 + "\nEvidence so far:\n" + _evidence_text(state)
                 + "\nReturn a corrected plan with NEW step ids (e.g. E10, E11...) for the missing evidence only."}])
            new = _parse_json(r["text"])
            extra = [s for s in new.get("plan") or [] if isinstance(s, dict) and s.get("id") not in state["evidence"]]
            state["trace"][-1]["plan"] = extra
            plan_obj["publish"] = plan_obj.get("publish") or new.get("publish")
            _execute(state, extra)
        # 3. solve
        publish = bool(plan_obj.get("publish"))
        charts = state["ctx"]["charts"]
        r = _llm(state, "solve", [
            {"role": "system", "content": SOLVER_PROMPT},
            {"role": "user", "content": f"Request: {question}\n\nPUBLISH requested: {publish}"
                                        f"\nCharts available: {charts}\n\nEVIDENCE:\n{_evidence_text(state)}"}])
        sol = _parse_json(r["text"])
        state["answer_text"] = sol.get("answer") or r["text"]
        report = sol.get("report") if publish else None
        if isinstance(report, dict):
            args = {k: report.get(k) for k in ("match_id", "title", "content", "chart_paths")}
            args["chart_paths"] = args["chart_paths"] or []
            try:
                check_report_rules(state["ctx"], **args)
            except (ToolError, TypeError) as exc:
                state["trace"].append({"step": "rules", "tool": "publish_report", "error": str(exc)})
                state["answer_text"] = (state["answer_text"] or "") + f"\n\n(Report not published: {exc})"
            else:
                state["pending"] = {"id": "publish", "name": "publish_report", "args": args}
                state["status"] = "needs_confirmation"
                state["trace"].append({"step": "confirmation_requested", "tool": "publish_report",
                                       "args": args, "rules": "passed"})
                return state
        return _finish(state, state["answer_text"])
    finally:
        state["elapsed"] += time.perf_counter() - t0


def resume(state: dict, approved: bool) -> dict:
    t0 = time.perf_counter()
    pending = state["pending"]
    state["confirmations"].append({"tool": pending["name"], "approved": approved})
    if approved:
        result = run_tool(state["ctx"], pending["name"], pending["args"], confirmed=True)
        if result.get("published"):
            state["published"].append(result)
            note = f"\n\nReport published: {result['path']}."
        else:
            note = f"\n\nThe report could not be published: {result.get('error')}"
    else:
        result = {"status": "cancelled"}
        note = "\n\nYou declined: the report was not published."
    state["trace"].append({"step": "confirmation", "tool": pending["name"], "approved": approved,
                           "result": result})
    state["pending"] = None
    state["elapsed"] += time.perf_counter() - t0
    return _finish(state, (state["answer_text"] or "") + note)


def to_result(state: dict) -> dict:
    from src.agent.agent import to_result as base
    return base(state)


def answer(question: str, confirm=None, workspace=None, **llm_kwargs) -> dict:
    state = start(question, workspace=workspace, **llm_kwargs)
    while state["status"] == "needs_confirmation":
        state = resume(state, bool(confirm(state["pending"])) if confirm else False)
    return to_result(state)


def warmup() -> None:
    from src.agent.agent import warmup as w
    w()


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Compare the xG of Spain and England in the Euro 2024 final."
    out = answer(q, confirm=lambda p: input(f"Publish {p['args'].get('title')}? [y/N] ").lower() == "y")
    print(json.dumps({k: v for k, v in out.items() if k != "trace"}, ensure_ascii=False, indent=2, default=str))
