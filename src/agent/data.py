"""StatsBomb Open Data, UEFA Euro 2024: download once, keep a compact local cache.

    python -m src.agent.data            # downloads the 51 matches (~2 min), then works offline

Source: https://github.com/statsbomb/open-data (free for non-commercial use, data provided by
StatsBomb). We do not use statsbombpy at run time: the raw JSON files are fetched once from
GitHub and compacted (only the fields the agent tools need) to
    data/processed/statsbomb/matches.json
    data/processed/statsbomb/events/<match_id>.json.gz      (~100 KB per match instead of ~3 MB)
    data/processed/statsbomb/lineups/<match_id>.json        (player name -> nickname)
so the agent tools run offline, fast and deterministically (needed for pass^3).

Conventions kept from StatsBomb: pitch 120 x 80, `minute` starts at 0 (a goal at "46" is
scored in the 47th minute), the attacking direction is always left -> right.
"""

from __future__ import annotations

import gzip
import json
import sys
import time
import unicodedata
import urllib.request
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "processed" / "statsbomb"
BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
COMPETITION_ID, SEASON_ID = 55, 282  # UEFA Euro 2024


def _fetch(url: str) -> object:
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


def _name(d: dict | None) -> str | None:
    return d.get("name") if isinstance(d, dict) else None


def compact_event(e: dict) -> dict:
    """Keep only what the tools use."""
    out = {"i": e["index"], "period": e["period"], "minute": e["minute"], "second": e["second"],
           "type": e["type"]["name"], "team": _name(e.get("team")), "player": _name(e.get("player")),
           "position": _name(e.get("position")), "loc": e.get("location"),
           "play_pattern": _name(e.get("play_pattern"))}
    if "shot" in e:
        s = e["shot"]
        out["shot"] = {"xg": round(s.get("statsbomb_xg", 0.0), 4), "outcome": _name(s.get("outcome")),
                       "body_part": _name(s.get("body_part")), "type": _name(s.get("type")),
                       "end": s.get("end_location")}
    if "pass" in e:
        p = e["pass"]
        out["pass"] = {"outcome": _name(p.get("outcome")) or "Complete",
                       "recipient": _name(p.get("recipient")), "end": p.get("end_location"),
                       "type": _name(p.get("type")), "cross": bool(p.get("cross")),
                       "shot_assist": bool(p.get("shot_assist")), "goal_assist": bool(p.get("goal_assist"))}
    card = (e.get("foul_committed") or {}).get("card") or (e.get("bad_behaviour") or {}).get("card")
    if card:
        out["card"] = card["name"]
    if "substitution" in e:
        out["replacement"] = _name(e["substitution"].get("replacement"))
    if e["type"]["name"] == "Starting XI":
        out["formation"] = e.get("tactics", {}).get("formation")
    return out


def download(force: bool = False) -> None:
    (CACHE / "events").mkdir(parents=True, exist_ok=True)
    (CACHE / "lineups").mkdir(parents=True, exist_ok=True)
    matches_path = CACHE / "matches.json"
    if force or not matches_path.exists():
        raw = _fetch(f"{BASE_URL}/matches/{COMPETITION_ID}/{SEASON_ID}.json")
        matches = [{"match_id": m["match_id"], "date": m["match_date"], "kick_off": m.get("kick_off"),
                    "stage": m["competition_stage"]["name"],
                    "home_team": m["home_team"]["home_team_name"],
                    "away_team": m["away_team"]["away_team_name"],
                    "home_score": m["home_score"], "away_score": m["away_score"],
                    "stadium": _name(m.get("stadium")), "referee": _name(m.get("referee"))}
                   for m in raw]
        matches.sort(key=lambda m: (m["date"], m.get("kick_off") or ""))
        matches_path.write_text(json.dumps(matches, ensure_ascii=False, indent=1), encoding="utf-8")
    matches = json.loads(matches_path.read_text(encoding="utf-8"))
    for n, m in enumerate(matches, 1):
        mid = m["match_id"]
        ev_path = CACHE / "events" / f"{mid}.json.gz"
        if force or not ev_path.exists():
            events = [compact_event(e) for e in _fetch(f"{BASE_URL}/events/{mid}.json")]
            with gzip.open(ev_path, "wt", encoding="utf-8") as f:
                json.dump(events, f, ensure_ascii=False, separators=(",", ":"))
        lu_path = CACHE / "lineups" / f"{mid}.json"
        if force or not lu_path.exists():
            lu = _fetch(f"{BASE_URL}/lineups/{mid}.json")
            compact = {t["team_name"]: [{"name": p["player_name"], "nickname": p.get("player_nickname"),
                                          "jersey": p.get("jersey_number")} for p in t["lineup"]]
                       for t in lu}
            lu_path.write_text(json.dumps(compact, ensure_ascii=False), encoding="utf-8")
        print(f"\r{n}/{len(matches)} matches cached", end="", flush=True)
    print()


# ------------------------------------------------------------------ access --
def _ensure() -> None:
    if not (CACHE / "matches.json").exists():
        download()


@lru_cache(maxsize=1)
def matches() -> list[dict]:
    _ensure()
    return json.loads((CACHE / "matches.json").read_text(encoding="utf-8"))


def match(match_id: int) -> dict | None:
    return next((m for m in matches() if m["match_id"] == int(match_id)), None)


@lru_cache(maxsize=64)
def events(match_id: int) -> tuple:
    path = CACHE / "events" / f"{int(match_id)}.json.gz"
    if not path.exists():
        download()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return tuple(json.load(f))


@lru_cache(maxsize=64)
def lineups(match_id: int) -> dict:
    path = CACHE / "lineups" / f"{int(match_id)}.json"
    if not path.exists():
        download()
    return json.loads(path.read_text(encoding="utf-8"))


def norm(text: str | None) -> str:
    """Lower case, no accents: 'Fabián Ruiz' -> 'fabian ruiz'."""
    text = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in text if not unicodedata.combining(c)).lower().strip()


def teams() -> list[str]:
    return sorted({m["home_team"] for m in matches()} | {m["away_team"] for m in matches()})


def resolve_team(name: str) -> str | None:
    """Exact (accent/case-insensitive) team name, or a unique prefix / substring match."""
    q = norm(name)
    all_teams = teams()
    for t in all_teams:
        if norm(t) == q:
            return t
    cands = [t for t in all_teams if q and q in norm(t)]
    return cands[0] if len(cands) == 1 else None


def nicknames(match_id: int) -> dict[str, str]:
    return {p["name"]: p["nickname"] or p["name"]
            for team in lineups(match_id).values() for p in team}


def player_matches(query: str, full_name: str, nickname: str | None = None) -> bool:
    q = norm(query)
    return bool(q) and (q in norm(full_name) or q in norm(nickname))


if __name__ == "__main__":
    download(force="--force" in sys.argv)
    print(f"{len(matches())} matches, {len(teams())} teams -> {CACHE}")
