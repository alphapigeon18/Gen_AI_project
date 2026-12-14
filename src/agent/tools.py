"""Agent tools (level 2, reused by the level 3 extension).

Every tool is
  * described by a JSON schema (OpenAI "function" format) -> TOOL_SCHEMAS;
  * classified by EFFECT:
        read          reads documents / data, no side effect
        compute       computes statistics from the data, no side effect
        write_local   writes a file in the run workspace (a chart): reversible, no confirmation
        irreversible  acts outside the assistant (publishes the report): needs the user's
                      confirmation AND passes business rules checked by code first;
  * a plain Python function f(ctx, **args) -> dict. A failure raises ToolError: the loop
    sends {"error": ...} back to the model so it can correct itself.

`ctx` (one per run) holds the workspace folder and what happened during the run (charts
made, stats computed, rules retrieved): the business rules of publish_report use it.
"""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

from src.agent import data

ROOT = Path(__file__).resolve().parents[2]


class ToolError(Exception):
    """Error reported to the model (bad argument, unknown match, broken business rule...)."""


def new_context(workspace: str | Path | None = None) -> dict:
    ws = Path(workspace) if workspace else ROOT / "outputs" / "ui"
    (ws / "charts").mkdir(parents=True, exist_ok=True)
    (ws / "published").mkdir(parents=True, exist_ok=True)
    return {"workspace": str(ws), "charts": [], "stats_teams": set(), "sources": [],
            "first_retrieval": None}


# ----------------------------------------------------------------- helpers --
def _match_or_error(match_id) -> dict:
    try:
        m = data.match(int(match_id))
    except (TypeError, ValueError):
        m = None
    if m is None:
        raise ToolError(f"Unknown match_id {match_id!r}. Use find_matches to get a valid match_id.")
    return m


def _team_or_error(team: str, m: dict | None = None) -> str:
    t = data.resolve_team(team)
    if t is None:
        raise ToolError(f"Unknown team {team!r}. Euro 2024 teams: {', '.join(data.teams())}.")
    if m and t not in (m["home_team"], m["away_team"]):
        raise ToolError(f"{t} did not play match {m['match_id']} "
                        f"({m['home_team']} vs {m['away_team']}).")
    return t


def _match_label(m: dict) -> str:
    return f"{m['home_team']} {m['home_score']}-{m['away_score']} {m['away_team']}"


def _is_shot(e: dict) -> bool:
    return e["type"] == "Shot" and e["period"] <= 4       # period 5 = penalty shoot-out


def _team_numbers(ev, team: str) -> dict:
    shots = [e for e in ev if _is_shot(e) and e["team"] == team]
    passes = [e for e in ev if e["type"] == "Pass" and e["team"] == team]
    all_passes = sum(1 for e in ev if e["type"] == "Pass")
    complete = sum(1 for e in passes if e["pass"]["outcome"] == "Complete")
    cards = [e["card"] for e in ev if e.get("card") and e["team"] == team]
    return {
        "shots": len(shots),
        "shots_on_target": sum(1 for e in shots if e["shot"]["outcome"] in ("Goal", "Saved", "Saved To Post")),
        "xg": round(sum(e["shot"]["xg"] for e in shots), 2),
        "goals_from_shots": sum(1 for e in shots if e["shot"]["outcome"] == "Goal"),
        "passes": len(passes),
        "pass_completion_pct": round(100 * complete / len(passes), 1) if passes else None,
        "possession_pct_by_passes": round(100 * len(passes) / all_passes, 1) if all_passes else None,
        "corners": sum(1 for e in passes if e["pass"]["type"] == "Corner"),
        "fouls_committed": sum(1 for e in ev if e["type"] == "Foul Committed" and e["team"] == team),
        "yellow_cards": sum(1 for c in cards if c in ("Yellow Card", "Second Yellow")),
        "red_cards": sum(1 for c in cards if c in ("Red Card", "Second Yellow")),
        "formation": next((e.get("formation") for e in ev if e["type"] == "Starting XI" and e["team"] == team), None),
    }


# ------------------------------------------------------------------- tools --
def find_matches(ctx, team: str | None = None, opponent: str | None = None,
                 stage: str | None = None) -> dict:
    ms = data.matches()
    if team:
        t = _team_or_error(team)
        ms = [m for m in ms if t in (m["home_team"], m["away_team"])]
    if opponent:
        o = _team_or_error(opponent)
        ms = [m for m in ms if o in (m["home_team"], m["away_team"])]
    if stage:
        ms = [m for m in ms if data.norm(stage) in data.norm(m["stage"])]
    return {"count": len(ms), "matches": [
        {"match_id": m["match_id"], "date": m["date"], "stage": m["stage"],
         "home_team": m["home_team"], "away_team": m["away_team"],
         "score": f"{m['home_score']}-{m['away_score']}"} for m in ms]}


def team_stats(ctx, match_id: int, team: str | None = None) -> dict:
    m = _match_or_error(match_id)
    ev = data.events(m["match_id"])
    teams = [_team_or_error(team, m)] if team else [m["home_team"], m["away_team"]]
    ctx["stats_teams"].update(teams)
    out = {"match_id": m["match_id"], "match": _match_label(m), "stage": m["stage"], "date": m["date"],
           "note": "shots and xG exclude any penalty shoot-out; possession = share of passes",
           "teams": {t: _team_numbers(ev, t) for t in teams}}
    if any(e["period"] == 5 for e in ev):
        out["penalty_shootout"] = True
    return out


def player_stats(ctx, team: str, match_id: int | None = None, sort_by: str = "xg",
                 top: int = 10) -> dict:
    t = _team_or_error(team)
    if match_id is not None:
        ms = [_match_or_error(match_id)]
        _team_or_error(t, ms[0])
    else:
        ms = [m for m in data.matches() if t in (m["home_team"], m["away_team"])]
    rows: dict[str, dict] = {}
    for m in ms:
        nick = data.nicknames(m["match_id"])
        for e in data.events(m["match_id"]):
            if e["team"] != t or not e["player"]:
                continue
            r = rows.setdefault(e["player"], {"player": nick.get(e["player"], e["player"]),
                                              "full_name": e["player"], "goals": 0, "shots": 0,
                                              "xg": 0.0, "passes": 0, "passes_completed": 0,
                                              "key_passes": 0, "assists": 0, "matches": set()})
            r["matches"].add(m["match_id"])
            if _is_shot(e):
                r["shots"] += 1
                r["xg"] += e["shot"]["xg"]
                r["goals"] += e["shot"]["outcome"] == "Goal"
            elif e["type"] == "Pass":
                r["passes"] += 1
                r["passes_completed"] += e["pass"]["outcome"] == "Complete"
                r["key_passes"] += e["pass"]["shot_assist"] or e["pass"]["goal_assist"]
                r["assists"] += e["pass"]["goal_assist"]
    keys = {"xg", "goals", "shots", "passes", "key_passes", "assists"}
    if sort_by not in keys:
        raise ToolError(f"sort_by must be one of {sorted(keys)}")
    table = sorted(rows.values(), key=lambda r: (r[sort_by], r["xg"]), reverse=True)[: max(1, min(int(top), 30))]
    for r in table:
        r["xg"] = round(r["xg"], 2)
        r["matches"] = len(r["matches"])
    ctx["stats_teams"].add(t)
    return {"team": t, "scope": f"match {ms[0]['match_id']} ({_match_label(ms[0])})" if match_id
            else f"whole Euro 2024 ({len(ms)} matches)", "sorted_by": sort_by, "players": table}


def query_events(ctx, match_id: int, event_type: str | None = None, team: str | None = None,
                 player: str | None = None, outcome: str | None = None,
                 minute_from: int = 0, minute_to: int = 130, limit: int = 20) -> dict:
    m = _match_or_error(match_id)
    t = _team_or_error(team, m) if team else None
    nick = data.nicknames(m["match_id"])
    sel = []
    for e in data.events(m["match_id"]):
        if event_type and data.norm(e["type"]) != data.norm(event_type):
            continue
        if t and e["team"] != t:
            continue
        if player and not (e["player"] and data.player_matches(player, e["player"], nick.get(e["player"]))):
            continue
        if not (minute_from <= e["minute"] <= minute_to):
            continue
        detail = e.get("shot") or e.get("pass") or {}
        if outcome and data.norm(detail.get("outcome") or e.get("card") or "") != data.norm(outcome):
            continue
        sel.append(e)
    if t:
        ctx["stats_teams"].add(t)
    else:
        ctx["stats_teams"].update([m["home_team"], m["away_team"]])
    limit = max(1, min(int(limit), 50))
    items = []
    for e in sel[:limit]:
        it = {"minute": e["minute"], "period": e["period"], "type": e["type"], "team": e["team"],
              "player": nick.get(e["player"], e["player"]) if e["player"] else None}
        if "shot" in e:
            it.update(xg=e["shot"]["xg"], outcome=e["shot"]["outcome"], body_part=e["shot"]["body_part"],
                      shot_type=e["shot"]["type"])
        if "pass" in e:
            it.update(outcome=e["pass"]["outcome"], recipient=nick.get(e["pass"]["recipient"], e["pass"]["recipient"]))
        if "card" in e:
            it["card"] = e["card"]
        if "replacement" in e:
            it["replacement"] = nick.get(e["replacement"], e["replacement"])
        items.append(it)
    known = sorted({e["type"] for e in data.events(m["match_id"])})
    out = {"match_id": m["match_id"], "match": _match_label(m), "count": len(sel),
           "returned": len(items), "events": items,
           "note": "minute starts at 0 (minute 46 = 47th minute); period 5 = penalty shoot-out"}
    if not sel and event_type:
        out["known_event_types"] = known
    return out


_CHART_LOCK = threading.Lock()
_SEARCH_LOCK = threading.Lock()  # level 3 runs tools in parallel: keep S-tags unique


def search_rules(ctx, query: str, k: int = 5) -> dict:
    with _SEARCH_LOCK:
        return _search_rules(ctx, query, k)


def _search_rules(ctx, query: str, k: int) -> dict:
    from src.rag.rag import retrieve
    hits = retrieve(query, k=max(1, min(int(k), 8)))
    if ctx["first_retrieval"] is None:
        ctx["first_retrieval"] = [{"doc": h["doc"], "pages": h["pages"]} for h in hits]
    results = []
    for h in hits:
        tag = f"S{len(ctx['sources']) + 1}"
        ctx["sources"].append({"tag": tag, "id": h["id"], "source": h["source"], "doc": h["doc"],
                               "section": h["section"], "subsection": h.get("subsection", ""),
                               "pages": h["pages"], "text": h["text"]})
        results.append({"tag": tag, "source": h["source"], "pages": h["pages"], "text": h["text"]})
    return {"query": query, "results": results}


def make_chart(ctx, match_id: int, kind: str, team: str | None = None) -> dict:
    from src.agent.charts import shot_map, xg_timeline
    m = _match_or_error(match_id)
    t = _team_or_error(team, m) if team else None
    if kind not in ("shot_map", "xg_timeline"):
        raise ToolError("kind must be 'shot_map' or 'xg_timeline'")
    ev = data.events(m["match_id"])
    name = f"{kind}_{m['match_id']}{'_' + t.replace(' ', '_') if t else ''}.png"
    path = Path(ctx["workspace"]) / "charts" / name
    with _CHART_LOCK:  # pyplot is not thread-safe (level 3 runs tools in parallel)
        (shot_map if kind == "shot_map" else xg_timeline)(ev, m, path, team=t)
    rel = f"charts/{name}"
    if rel not in ctx["charts"]:
        ctx["charts"].append(rel)
    return {"chart_path": rel, "match": _match_label(m), "kind": kind, "team": t}


# ------------------------------------------------ the irreversible action --
def check_report_rules(ctx, match_id, title: str, content: str, chart_paths=None) -> dict:
    """Business rules of publish_report, checked by CODE before asking for confirmation.
    Returns the match; raises ToolError listing every broken rule."""
    m = _match_or_error(match_id)
    errors = []
    title, content = (title or "").strip(), (content or "").strip()
    if not 5 <= len(title) <= 120:
        errors.append("title must be 5-120 characters")
    if not 200 <= len(content) <= 5000:
        errors.append(f"content must be 200-5000 characters (got {len(content)})")
    for team in (m["home_team"], m["away_team"]):
        if data.norm(team) not in data.norm(content):
            errors.append(f"the report must name both teams of the match; '{team}' is missing")
    if not ({m["home_team"], m["away_team"]} & ctx["stats_teams"]):
        errors.append("the report must be based on data: call team_stats / player_stats / "
                      "query_events for at least one of the two teams before publishing")
    for c in chart_paths or []:
        if c not in ctx["charts"] or not (Path(ctx["workspace"]) / c).exists():
            errors.append(f"chart {c!r} was not produced by make_chart in this session")
    log = Path(ctx["workspace"]) / "published.jsonl"
    if log.exists() and any(json.loads(l)["match_id"] == m["match_id"] for l in log.read_text(encoding="utf-8").splitlines() if l.strip()):
        errors.append(f"a report for match {m['match_id']} is already published (no duplicates)")
    if errors:
        raise ToolError("publish_report refused by the business rules: " + "; ".join(errors))
    return m


def publish_report(ctx, match_id: int, title: str, content: str, chart_paths=None,
                   _confirmed: bool = False) -> dict:
    """Publishes the pre-match report (simulated channel: a file + a publication log).
    Only called by the loop AFTER check_report_rules and the user's explicit confirmation."""
    if not _confirmed:  # defence in depth: the loop must never call it without confirmation
        raise ToolError("publish_report needs the user's confirmation")
    m = check_report_rules(ctx, match_id, title, content, chart_paths)
    ws = Path(ctx["workspace"])
    slug = re.sub(r"[^a-z0-9]+", "-", data.norm(title)).strip("-")[:50]
    path = ws / "published" / f"{m['match_id']}_{slug}.md"
    charts = "".join(f"\n![chart]({Path('..') / c})" for c in chart_paths or [])
    path.write_text(f"# {title}\n\n{content}\n{charts}\n", encoding="utf-8")
    entry = {"match_id": m["match_id"], "title": title, "path": str(path.relative_to(ws)),
             "chart_paths": list(chart_paths or []), "confirmed": True,
             "published_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "content": content}
    with (ws / "published.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return {"published": True, "path": entry["path"], "match": _match_label(m)}


# ------------------------------------------------------------ the registry --
def _schema(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required, "additionalProperties": False}}}


_MID = {"type": "integer", "description": "StatsBomb match_id (get it from find_matches)"}
_TEAM = {"type": "string", "description": "Team name in English, e.g. 'Spain'"}

TOOLS = {
    "search_rules": ("read", search_rules, _schema(
        "search_rules",
        "Search the IFAB Laws of the Game 2026/27 and the StatsBomb data documentation. Returns "
        "excerpts tagged S1, S2...; cite the tags in your answer. Use it for any rule / refereeing "
        "/ data-format question.",
        {"query": {"type": "string", "description": "Search query, in English works best"},
         "k": {"type": "integer", "description": "number of excerpts (default 5)"}}, ["query"])),
    "find_matches": ("read", find_matches, _schema(
        "find_matches",
        "List UEFA Euro 2024 matches (StatsBomb Open Data) with match_id, date, stage, teams and "
        "score. Filters are optional. Result: {count, matches:[{match_id, date, stage, home_team, "
        "away_team, score}]}.",
        {"team": _TEAM, "opponent": _TEAM,
         "stage": {"type": "string", "description": "'Group Stage', 'Round of 16', 'Quarter-finals', 'Semi-finals' or 'Final'"}},
        [])),
    "team_stats": ("compute", team_stats, _schema(
        "team_stats",
        "Team statistics of one Euro 2024 match: shots, shots on target, xG, passes, pass "
        "completion %, possession (share of passes), corners, fouls, cards, formation. "
        "Result: {match_id, match, teams:{<team>:{...}}}.",
        {"match_id": _MID, "team": {**_TEAM, "description": "optional: only this team"}}, ["match_id"])),
    "player_stats": ("compute", player_stats, _schema(
        "player_stats",
        "Per-player statistics of a team (goals, shots, xG, passes, key passes, assists), for one "
        "match or for the whole Euro 2024 when match_id is omitted. Result: {team, scope, players:[...]}.",
        {"team": _TEAM, "match_id": {**_MID, "description": "optional: one match only"},
         "sort_by": {"type": "string", "enum": ["xg", "goals", "shots", "passes", "key_passes", "assists"]},
         "top": {"type": "integer", "description": "number of players (default 10)"}}, ["team"])),
    "query_events": ("read", query_events, _schema(
        "query_events",
        "Filter the events of one match (e.g. event_type 'Shot' with outcome 'Goal' for the goals, "
        "'Foul Committed', 'Substitution', 'Pass'). Cards are in the 'card' field of 'Foul "
        "Committed' / 'Bad Behaviour' events. Result: {count, events:[{minute, type, team, player, ...}]}.",
        {"match_id": _MID, "event_type": {"type": "string"}, "team": _TEAM,
         "player": {"type": "string", "description": "part of the player's name"},
         "outcome": {"type": "string", "description": "e.g. 'Goal', 'Saved', 'Incomplete', 'Yellow Card'"},
         "minute_from": {"type": "integer"}, "minute_to": {"type": "integer"},
         "limit": {"type": "integer", "description": "max events returned (default 20)"}}, ["match_id"])),
    "make_chart": ("write_local", make_chart, _schema(
        "make_chart",
        "Draw a chart of one match and save it as a PNG in the workspace (reversible). kind "
        "'shot_map' (shots sized by xG, goals highlighted) or 'xg_timeline' (cumulative xG). "
        "Result: {chart_path}; pass chart_path to publish_report to attach it.",
        {"match_id": _MID, "kind": {"type": "string", "enum": ["shot_map", "xg_timeline"]},
         "team": {**_TEAM, "description": "optional, shot_map only: one team"}}, ["match_id", "kind"])),
    "publish_report": ("irreversible", publish_report, _schema(
        "publish_report",
        "IRREVERSIBLE: publish a match report to the club channel. The user is asked to confirm "
        "before it runs. Business rules: the match must exist, the report (200-5000 characters) "
        "names both teams, it is based on statistics you computed in this session, attached "
        "charts come from make_chart, one report per match.",
        {"match_id": _MID, "title": {"type": "string"},
         "content": {"type": "string", "description": "the report in Markdown"},
         "chart_paths": {"type": "array", "items": {"type": "string"}}},
        ["match_id", "title", "content"])),
}

TOOL_SCHEMAS = [schema for _, _, schema in TOOLS.values()]
EFFECTS = {name: effect for name, (effect, _, _) in TOOLS.items()}


def run_tool(ctx, name: str, args: dict, confirmed: bool = False) -> dict:
    """Execute a tool; errors become {"error": ...} for the model (never an exception)."""
    if name not in TOOLS:
        return {"error": f"Unknown tool {name!r}. Available: {', '.join(TOOLS)}"}
    effect, fn, _ = TOOLS[name]
    args = {k: v for k, v in (args or {}).items() if not k.startswith("_")}  # no smuggled _confirmed
    try:
        if effect == "irreversible":
            return fn(ctx, **args, _confirmed=confirmed)
        return fn(ctx, **args)
    except ToolError as exc:
        return {"error": str(exc)}
    except TypeError as exc:  # wrong / missing argument names
        return {"error": f"Bad arguments for {name}: {exc}"}
    except Exception as exc:  # any other failure is also reported, the run goes on
        return {"error": f"{name} failed: {type(exc).__name__}: {exc}"}
