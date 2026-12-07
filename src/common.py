"""Things shared by every level: the answer contract and the status markers.

Every level exposes   answer(question: str) -> dict   with at least:
    answer   str    text shown to the user (markers removed)
    status   str    "answered" | "abstained" | "clarify" | "refused"
    sources  list   [{id, source, section, subsection, pages, text}]  ([] at level 0)
    tokens   dict   {tokens_in, tokens_out, llm_calls}
    latency  float  seconds, end to end (includes retrieval / query encoding)
    trace    list   steps [{step, ...}] -> written to JSONL by eval.py / the UI

The model signals a non-answer with a marker at the very start of its reply.
Markers make abstention / clarification / refusal measurable by code
(no judge needed), identically for levels 0, 1 and 2.
"""

from __future__ import annotations

import re

MARKERS = {
    "[ABSTAIN]": "abstained",        # in scope, but the answer is not known / not in the documents
    "[CLARIFY]": "clarify",          # the question is ambiguous: ask a precise question back
    "[OUT_OF_SCOPE]": "refused",     # not about football rules / StatsBomb data
}

MARKER_INSTRUCTIONS = """Reply format (mandatory, it is parsed by code):
- If you cannot answer reliably, start your reply with [ABSTAIN] then say briefly what is missing.
- If the question is ambiguous (several readings lead to different answers, or a key detail is
  missing), start with [CLARIFY] then ask ONE short clarifying question.
- If the request is not about football (rules, refereeing, match data), start with [OUT_OF_SCOPE]
  then politely say what you can help with.
- Otherwise answer directly, without any marker."""


def parse_status(text: str) -> tuple[str, str]:
    """Return (status, text without marker)."""
    stripped = text.strip()
    for marker, status in MARKERS.items():
        if stripped.upper().startswith(marker):
            return status, stripped[len(marker):].strip()
    # tolerate the marker on the first line but not first (e.g. "**[ABSTAIN]**")
    first = stripped.split("\n", 1)[0]
    for marker, status in MARKERS.items():
        if marker in first.upper():
            return status, re.sub(re.escape(marker), "", stripped, count=1, flags=re.I).strip()
    return "answered", stripped
