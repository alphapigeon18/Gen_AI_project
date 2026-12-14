"""Level 2: tool-using agent (ReAct-style loop written WITHOUT any agent framework).

    python -m src.agent.agent "Who scored in the Euro 2024 final?"

The loop (all in this file, plain Python):
  1. the model receives the conversation + the JSON schemas of the tools (src/agent/tools.py);
  2. if it asks for tools, each call is executed and its result (or {"error": ...}) is sent back
     as a "tool" message: errors never crash the run, the model sees them and can correct itself;
  3. an IRREVERSIBLE tool (publish_report) is never executed directly:
        a. its business rules are checked by code (tools.check_report_rules); a broken rule is
           returned to the model as an error;
        b. if the rules pass, the run PAUSES with status "needs_confirmation" and the pending
           action; the caller (Streamlit button, or the eval's simulated user) calls
           resume(state, approved=True/False). A refusal is sent to the model as a tool result.
  4. bounds: AGENT_MAX_STEPS model calls and AGENT_MAX_TOKENS tokens (prompt + completion,
     cumulated) per run; when a bound is hit the run stops with an abstention.
  5. every step (model call, tool call, arguments, result size, tokens, latency, confirmation)
     is appended to the trace -> JSONL (eval/traces, outputs/traces).

Same contract as levels 0/1 (src/common.py), plus "workspace" and "published".
"""

from __future__ import annotations

import json
import os
import re
import sys
import time

from src.agent.tools import (EFFECTS, TOOL_SCHEMAS, ToolError, check_report_rules, new_context,
                             run_tool)
from src.common import MARKER_INSTRUCTIONS, parse_status
from src.llm import add_usage, chat, empty_usage

LEVEL = 2
MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "8"))
MAX_TOKENS = int(os.getenv("AGENT_MAX_TOKENS", "30000"))
TOOL_RESULT_CHARS = 6000  # a tool result longer than this is truncated (token budget)

SYSTEM_PROMPT = f"""You are Football Analyst, an assistant for a football club's analysts.
Your scope: the IFAB Laws of the Game 2026/27, the StatsBomb Open Data documentation, and the
UEFA Euro 2024 match data (StatsBomb Open Data, 51 matches). You have tools; use them, never
your memory, for any rule, number or match fact.

How to work
- Rules / refereeing / data-format questions: call search_rules, then answer citing the excerpt
  tags, e.g. "... 9.15 m [S2]." Cite only tags returned by search_rules. If the excerpts do not
  contain the answer, abstain.
- Match questions: find the match_id with find_matches, then use team_stats, player_stats or
  query_events. Quote the numbers returned by the tools exactly. StatsBomb minutes start at 0.
- Charts: make_chart returns a chart_path that you can attach to a report.
- publish_report is IRREVERSIBLE: call it only when the user asked for a report to be
  published; the user will be asked to confirm. If the user declines, do not retry: say that
  nothing was published. If a tool returns an error, fix the arguments or explain the problem.
- Be efficient: call independent tools in the same turn when possible, stop as soon as you can
  answer. Final answer: in the language of the question, at most 150 words.

{MARKER_INSTRUCTIONS}
"""

CITATION_RE = re.compile(r"\[S(\d+)\]")


def _usage_total(u: dict) -> int:
    return u["tokens_in"] + u["tokens_out"]


def _assistant_message(r: dict) -> dict:
    msg = {"role": "assistant", "content": r["text"] or None}
    if r["tool_calls"]:
        msg["tool_calls"] = [{"id": tc["id"], "type": "function",
                              "function": {"name": tc["function"]["name"],
                                           "arguments": tc["function"]["arguments"]}}
                             for tc in r["tool_calls"]]
    return msg


def _tool_message(call_id: str, result: dict) -> dict:
    text = json.dumps(result, ensure_ascii=False, default=str)
    if len(text) > TOOL_RESULT_CHARS:
        text = text[:TOOL_RESULT_CHARS] + '... [truncated: ask for fewer rows]'
    return {"role": "tool", "tool_call_id": call_id, "content": text}


def start(question: str, workspace=None, history: list[dict] | None = None, **llm_kwargs) -> dict:
    """Create a run and execute it until it finishes or needs a confirmation."""
    state = {"level": LEVEL, "question": question, "ctx": new_context(workspace),
             "messages": [{"role": "system", "content": SYSTEM_PROMPT}, *(history or []),
                          {"role": "user", "content": question}],
             "usage": empty_usage(), "trace": [], "steps": 0, "elapsed": 0.0,
             "status": "running", "pending": None, "queue": [], "llm_kwargs": llm_kwargs,
             "published": [], "confirmations": []}
    return _run(state)


def resume(state: dict, approved: bool) -> dict:
    """Answer the pending confirmation, then continue the loop."""
    pending = state["pending"]
    assert state["status"] == "needs_confirmation" and pending, "nothing to confirm"
    t0 = time.perf_counter()
    state["confirmations"].append({"tool": pending["name"], "approved": approved})
    if approved:
        result = run_tool(state["ctx"], pending["name"], pending["args"], confirmed=True)
        if result.get("published"):
            state["published"].append(result)
    else:
        result = {"status": "cancelled", "message": "The user declined: nothing was published. "
                  "Do not call publish_report again; tell the user."}
    state["trace"].append({"step": "confirmation", "tool": pending["name"], "approved": approved,
                           "result": result})
    state["messages"].append(_tool_message(pending["id"], result))
    state["pending"], state["status"] = None, "running"
    state["elapsed"] += time.perf_counter() - t0
    return _run(state)


def _process_calls(state: dict) -> bool:
    """Execute queued tool calls. Returns False if the run paused for a confirmation."""
    ctx = state["ctx"]
    while state["queue"]:
        tc = state["queue"].pop(0)
        name, call_id = tc["function"]["name"], tc["id"]
        t0 = time.perf_counter()
        try:
            args = json.loads(tc["function"]["arguments"] or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except (json.JSONDecodeError, ValueError) as exc:
            result = {"error": f"Invalid JSON arguments: {exc}"}
            args = None
        if args is not None and EFFECTS.get(name) == "irreversible":
            try:
                clean = {k: v for k, v in args.items() if not k.startswith("_")}
                check_report_rules(ctx, **clean)
            except ToolError as exc:
                result = {"error": str(exc)}
            except TypeError as exc:
                result = {"error": f"Bad arguments for {name}: {exc}"}
            else:
                state["pending"] = {"id": call_id, "name": name, "args": clean}
                state["status"] = "needs_confirmation"
                state["trace"].append({"step": "confirmation_requested", "tool": name, "args": clean,
                                       "rules": "passed"})
                return False
        elif args is not None:
            result = run_tool(ctx, name, args)
        state["trace"].append({"step": "tool", "tool": name, "effect": EFFECTS.get(name, "unknown"),
                               "args": args, "error": result.get("error"),
                               "result_chars": len(json.dumps(result, default=str)),
                               "latency": round(time.perf_counter() - t0, 3)})
        state["messages"].append(_tool_message(call_id, result))
    return True


def _finish(state: dict, text: str, forced: str | None = None) -> dict:
    status, clean = parse_status(text)
    if forced:
        status, clean = "abstained", forced
    sources_by_tag = {s["tag"]: s for s in state["ctx"]["sources"]}
    cited = sorted({f"S{n}" for n in CITATION_RE.findall(clean)} & set(sources_by_tag), key=lambda t: int(t[1:]))
    state.update(status="done", final={"answer": clean, "status": status,
                                       "sources": [sources_by_tag[t] for t in cited]})
    state["trace"].append({"step": "final", "status": status, "cited": cited,
                           "uncited": status == "answered" and bool(state["ctx"]["sources"]) and not cited})
    return state


def _run(state: dict) -> dict:
    t0 = time.perf_counter()
    try:
        if not _process_calls(state):
            return state
        while True:
            if state["steps"] >= MAX_STEPS:
                _finish(state, "", forced=f"I stopped after {MAX_STEPS} steps without a reliable answer "
                                          "(step budget reached).")
                state["trace"].append({"step": "budget", "reason": "max_steps"})
                return state
            if _usage_total(state["usage"]) >= MAX_TOKENS:
                _finish(state, "", forced=f"I stopped: the token budget ({MAX_TOKENS}) is exhausted.")
                state["trace"].append({"step": "budget", "reason": "max_tokens"})
                return state
            r = chat(state["messages"], tools=TOOL_SCHEMAS, max_tokens=1200, **state["llm_kwargs"])
            state["steps"] += 1
            add_usage(state["usage"], r)
            state["trace"].append({"step": "llm", "n": state["steps"], "tokens_in": r["tokens_in"],
                                   "tokens_out": r["tokens_out"], "latency": r["latency"],
                                   "cached": r["cached"],
                                   "tool_calls": [tc["function"]["name"] for tc in r["tool_calls"]]})
            state["messages"].append(_assistant_message(r))
            if not r["tool_calls"]:
                return _finish(state, r["text"])
            state["queue"] = list(r["tool_calls"])
            if not _process_calls(state):
                return state
    finally:
        state["elapsed"] += time.perf_counter() - t0


def to_result(state: dict) -> dict:
    """The common answer contract (src/common.py)."""
    final = state.get("final") or {"answer": "Waiting for your confirmation.", "status": "pending",
                                   "sources": []}
    ctx = state["ctx"]
    out = {"level": state["level"], "question": state["question"], "answer": final["answer"],
           "status": final["status"], "sources": final["sources"], "tokens": dict(state["usage"]),
           "latency": round(state["elapsed"], 3), "trace": state["trace"],
           "workspace": ctx["workspace"], "charts": list(ctx["charts"]),
           "published": state["published"], "confirmations": state["confirmations"],
           "pending": state["pending"]}
    if ctx.get("first_retrieval") is not None:
        out["retrieved_pages"] = ctx["first_retrieval"]
    return out


def answer(question: str, confirm=None, workspace=None, **llm_kwargs) -> dict:
    """Run to the end. `confirm(pending_action) -> bool` answers confirmation requests;
    by default every irreversible action is DECLINED (safe default for batch evaluation)."""
    state = start(question, workspace=workspace, **llm_kwargs)
    while state["status"] == "needs_confirmation":
        state = resume(state, bool(confirm(state["pending"])) if confirm else False)
    return to_result(state)


def warmup() -> None:
    try:
        from src.rag.rag import warmup as rag_warmup
        rag_warmup()
    except Exception:
        pass


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Who scored the goals of the Euro 2024 final?"

    def ask(p):
        print(f"\nCONFIRM {p['name']}({json.dumps(p['args'], ensure_ascii=False)[:400]})")
        return input("Publish? [y/N] ").strip().lower() == "y"
    out = answer(q, confirm=ask)
    for s in out["sources"]:
        s["text"] = s["text"][:100] + "..."
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
