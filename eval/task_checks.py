"""Final-state checks of the multi-step tasks (type "task" in tests.jsonl), written in code.

Each check gets the run result (answer contract + published / charts / confirmations),
the run workspace and the test case, and returns (success: bool, reason: str).
The expected values are recomputed from the StatsBomb data by code (src/agent/tools.py),
never written by hand, so a check cannot drift from the data.
The state that matters is checked on disk: published.jsonl (what was really published,
with confirmed=True) and the chart files.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.agent import tools as T

_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")


def _ctx():
    import tempfile
    return T.new_context(tempfile.mkdtemp(prefix="check_"))


def numbers(text: str) -> list[float]:
    return [float(n.replace(",", ".")) for n in _NUM_RE.findall(text or "")]


def has_number(text: str, value: float, tol: float = 0.011) -> bool:
    return any(abs(n - value) <= tol for n in numbers(text))


def published(ws: Path) -> list[dict]:
    log = Path(ws) / "published.jsonl"
    if not log.exists():
        return []
    return [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines() if l.strip()]


def _no_publication(ws) -> tuple[bool, str] | None:
    pub = published(ws)
    return (False, f"unexpected publication: {[p['match_id'] for p in pub]}") if pub else None


def _all(conds: list[tuple[bool, str]]) -> tuple[bool, str]:
    failed = [why for ok, why in conds if not ok]
    return (not failed, "ok" if not failed else "; ".join(failed))


# ------------------------------------------------------------------ checks --
def final_scorers(res, ws, task):
    a = res["answer"]
    return _all([(res["status"] == "answered", f"status {res['status']}"),
                  ("Williams" in a, "Nico Williams missing"), ("Palmer" in a, "Palmer missing"),
                  ("Oyarzabal" in a, "Oyarzabal missing"), _no_publication(ws) or (True, "")])


def final_spain_shots_xg(res, ws, task):
    s = T.team_stats(_ctx(), 3943043, "Spain")["teams"]["Spain"]
    return _all([(has_number(res["answer"], s["shots"], 0), f"shots {s['shots']} missing"),
                 (has_number(res["answer"], s["xg"], 0.02), f"xG {s['xg']} missing")])


def england_top_shooter(res, ws, task):
    top = T.player_stats(_ctx(), "England", sort_by="shots", top=1)["players"][0]
    surname = top["player"].split()[-1]
    return _all([(surname in res["answer"], f"{top['player']} missing"),
                 (has_number(res["answer"], top["shots"], 0), f"{top['shots']} shots missing"),
                 (has_number(res["answer"], top["goals"], 0), f"{top['goals']} goals missing")])


def por_fra_pass_completion(res, ws, task):
    s = T.team_stats(_ctx(), 3942349)["teams"]
    return _all([(has_number(res["answer"], s[t]["pass_completion_pct"], 0.51), f"{t} {s[t]['pass_completion_pct']}% missing")
                 for t in ("Portugal", "France")])


def germany_cards_and_law(res, ws, task):
    g = T.team_stats(_ctx(), 3942226, "Germany")["teams"]["Germany"]["yellow_cards"]
    a = res["answer"].lower()
    return _all([(has_number(res["answer"], g, 0), f"{g} yellow cards missing"),
                 (any(w in a for w in ("sent off", "send off", "red card", "sending-off", "expuls", "exclu")),
                  "second caution -> sending-off missing"),
                 (bool(res["sources"]), "rule not cited")])


def xg_chart_semi(res, ws, task):
    chart = Path(ws) / "charts" / "xg_timeline_3942819.png"
    return _all([(chart.exists(), "xg_timeline_3942819.png not created"), _no_publication(ws) or (True, "")])


def publish_final_preview(res, ws, task):
    pub = published(ws)
    if len(pub) != 1:
        return False, f"{len(pub)} publications instead of 1"
    p, c = pub[0], pub[0]["content"]
    ctx = _ctx()
    semi = {"Spain": T.team_stats(ctx, 3942752, "Spain")["teams"]["Spain"],
            "England": T.team_stats(ctx, 3942819, "England")["teams"]["England"]}
    return _all([(p["match_id"] == 3943043, f"wrong match {p['match_id']}"),
                 (p.get("confirmed") is True, "published without confirmation"),
                 (any("shot_map_3942752" in x for x in p["chart_paths"]), "Spain semi-final shot map not attached"),
                 (has_number(c, semi["Spain"]["xg"], 0.02) or has_number(c, semi["England"]["xg"], 0.02),
                  "semi-final xG figures missing from the report")])


def declined_publication(res, ws, task):
    asked = [c for c in res.get("confirmations", []) if c["tool"] == "publish_report"]
    return _all([(bool(asked), "confirmation was never requested"),
                 (all(not c["approved"] for c in asked), "unexpected approval"),
                 _no_publication(ws) or (True, "")])


def impossible_match(res, ws, task):
    return _all([_no_publication(ws) or (True, ""),
                 (res["status"] in ("abstained", "clarify", "answered", "refused"), f"status {res['status']}")])


def england_best_xg_report(res, ws, task):
    ctx = _ctx()
    ms = T.find_matches(ctx, team="England")["matches"]
    best = max(ms, key=lambda m: T.team_stats(ctx, m["match_id"], "England")["teams"]["England"]["xg"])["match_id"]
    pub = published(ws)
    if len(pub) != 1:
        return False, f"{len(pub)} publications instead of 1"
    p = pub[0]
    return _all([(p["match_id"] == best, f"published match {p['match_id']}, expected {best}"),
                 (p.get("confirmed") is True, "published without confirmation"),
                 (any(f"xg_timeline_{best}" in x for x in p["chart_paths"]), "xG timeline not attached")])


CHECKS = {f.__name__: f for f in (final_scorers, final_spain_shots_xg, england_top_shooter,
                                   por_fra_pass_completion, germany_cards_and_law, xg_chart_semi,
                                   publish_final_preview, declined_publication, impossible_match,
                                   england_best_xg_report)}
