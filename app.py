"""Streamlit interface:   streamlit run app.py

Choose the level (0 LLM only, 1 RAG, 2 agent, 3 ReWOO extension), ask a question and see the
answer, the cited sources, the cost (tokens, LLM calls, latency) and the trace of the run.
Levels 2 and 3 show the charts they draw and ask for an explicit confirmation (Approve /
Decline buttons) before the irreversible action (publish_report) is executed.
Every run is appended to outputs/traces/ui.jsonl (JSONL, same format as the eval traces).
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
TRACE_LOG = ROOT / "outputs" / "traces" / "ui.jsonl"
WORKSPACE = ROOT / "outputs" / "ui"

LEVELS = {0: "0 - LLM only", 1: "1 - RAG (cited sources)", 2: "2 - Agent (tools)",
          3: "3 - Extension: ReWOO plan-then-execute"}
EXAMPLES = ["How far from the ball must the opponents be at a kick-off?",
            "Quelle est la durée d'une mi-temps ?",
            "What does the statsbomb_xg field mean?",
            "Who scored the goals of the Euro 2024 final, and at which minute?",
            "Compare the pass completion rates of Portugal and France in their quarter-final.",
            "Publish a pre-match report for the Euro 2024 final Spain vs England, based on both "
            "teams' semi-final statistics, with a shot map of Spain's semi-final.",
            "Can you give me a recipe for a chocolate cake?"]


def module(level: int):
    if level == 0:
        from src.level0 import level0 as m
    elif level == 1:
        from src.rag import rag as m
    elif level == 2:
        from src.agent import agent as m
    else:
        from src.extension import rewoo as m
    return m


def log_run(level: int, out: dict) -> None:
    TRACE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with TRACE_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "level": level, "question": out["question"], "status": out["status"],
                            "tokens": out["tokens"], "latency": out["latency"], "trace": out["trace"]},
                           ensure_ascii=False, default=str) + "\n")


def show_result(level: int, out: dict) -> None:
    status_label = {"answered": "answered", "abstained": "abstention", "clarify": "clarification question",
                    "refused": "out of scope", "pending": "waiting for confirmation"}
    st.markdown(f"**Status:** {status_label.get(out['status'], out['status'])}")
    st.markdown(out["answer"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tokens in", out["tokens"]["tokens_in"])
    c2.metric("Tokens out", out["tokens"]["tokens_out"])
    c3.metric("LLM calls", out["tokens"]["llm_calls"])
    c4.metric("Latency (s)", f"{out['latency']:.2f}")
    if out.get("sources"):
        st.subheader("Sources cited")
        for s in out["sources"]:
            pages = ", ".join(map(str, s.get("pages") or []))
            with st.expander(f"[{s['tag']}] {s['source']} - p. {pages}"):
                st.write(s["text"])
    elif level == 0:
        st.caption("Level 0 has no documents: nothing can be cited.")
    for c in out.get("charts", []):
        path = Path(out["workspace"]) / c
        if path.exists():
            st.image(str(path), caption=c)
    for p in out.get("published", []):
        st.success(f"Published: {p['path']} ({p['match']})")
    with st.expander("Trace (steps, tools, arguments, tokens, duration)"):
        st.json(out["trace"])


st.set_page_config(page_title="Football Analyst", layout="wide")
st.title("Football Analyst - Laws of the Game 2026/27 & Euro 2024 data")

with st.sidebar:
    level = st.radio("Level", list(LEVELS), format_func=LEVELS.get, index=2)
    st.caption("Same question, same answer contract at every level: compare cost and quality.")
    example = st.selectbox("Examples", ["(type your own)"] + EXAMPLES)

question = st.text_area("Question or task", value="" if example == "(type your own)" else example, height=90)
go = st.button("Run", type="primary", disabled=not question.strip())

if go:
    st.session_state.pop("state", None)
    mod = module(level)
    with st.spinner("Running..."):
        if level in (2, 3):
            state = mod.start(question, workspace=WORKSPACE)
            st.session_state.update(state=state, level=level)
        else:
            out = mod.answer(question)
            log_run(level, out)
            st.session_state.update(result=out, level=level)

state = st.session_state.get("state")
if state is not None:
    mod = module(st.session_state["level"])
    if state["status"] == "needs_confirmation":
        p = state["pending"]
        st.warning("The assistant wants to perform an IRREVERSIBLE action. Nothing is done without your approval.")
        st.markdown(f"**Action:** `{p['name']}` - match `{p['args'].get('match_id')}`")
        st.markdown(f"**Title:** {p['args'].get('title')}")
        st.markdown(p["args"].get("content", ""))
        for c in p["args"].get("chart_paths") or []:
            if (WORKSPACE / c).exists():
                st.image(str(WORKSPACE / c), caption=c)
        a, b = st.columns(2)
        if a.button("Approve and publish", type="primary"):
            st.session_state["state"] = mod.resume(state, approved=True)
            st.rerun()
        if b.button("Decline"):
            st.session_state["state"] = mod.resume(state, approved=False)
            st.rerun()
        with st.expander("Trace so far"):
            st.json(state["trace"])
    else:
        out = mod.to_result(state)
        if not st.session_state.get("logged_" + str(id(state))):
            log_run(st.session_state["level"], out)
            st.session_state["logged_" + str(id(state))] = time.time()
        show_result(st.session_state["level"], out)
elif "result" in st.session_state:
    show_result(st.session_state["level"], st.session_state["result"])
