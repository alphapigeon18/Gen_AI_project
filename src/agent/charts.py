"""Charts for make_chart (matplotlib only, headless). StatsBomb pitch: 120 x 80, attack left -> right."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Arc, Rectangle  # noqa: E402

COLORS = ("#1f5fbf", "#d1495b")


def _half_pitch(ax):
    ax.set_xlim(60, 121)
    ax.set_ylim(81, -1)          # StatsBomb y grows downwards
    ax.set_aspect("equal")
    ax.axis("off")
    for patch in (Rectangle((60, 0), 60, 80, fill=False), Rectangle((102, 18), 18, 44, fill=False),
                  Rectangle((114, 30), 6, 20, fill=False), Rectangle((120, 36), 1.5, 8, fill=False),
                  Arc((108, 40), 20, 20, theta1=127, theta2=233), Arc((60, 40), 20, 20, theta1=-90, theta2=90)):
        patch.set_edgecolor("#555")
        ax.add_patch(patch)
    ax.plot([108], [40], "o", color="#555", ms=2)


def shot_map(events, match: dict, path: Path, team: str | None = None) -> None:
    teams = [team] if team else [match["home_team"], match["away_team"]]
    fig, axes = plt.subplots(1, len(teams), figsize=(5 * len(teams), 4.6))
    axes = [axes] if len(teams) == 1 else axes
    for ax, t, color in zip(axes, teams, COLORS):
        _half_pitch(ax)
        shots = [e for e in events if e["type"] == "Shot" and e["period"] <= 4 and e["team"] == t]
        for e in shots:
            goal = e["shot"]["outcome"] == "Goal"
            ax.scatter(e["loc"][0], e["loc"][1], s=40 + 900 * e["shot"]["xg"],
                       color=color if goal else "none", edgecolors=color, linewidths=1.5,
                       alpha=0.9, zorder=3, marker="*" if goal else "o")
        xg = sum(e["shot"]["xg"] for e in shots)
        goals = sum(e["shot"]["outcome"] == "Goal" for e in shots)
        ax.set_title(f"{t}: {len(shots)} shots, xG {xg:.2f}, {goals} goal(s)", fontsize=10)
    fig.suptitle(f"Shot map - {match['home_team']} {match['home_score']}-{match['away_score']} "
                 f"{match['away_team']} ({match['stage']}, {match['date']})\nmarker size = xG, star = goal",
                 fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def xg_timeline(events, match: dict, path: Path, team: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    last = max((e["minute"] for e in events if e["period"] <= 4), default=90)
    for t, color in zip((match["home_team"], match["away_team"]), COLORS):
        shots = sorted((e for e in events if e["type"] == "Shot" and e["period"] <= 4 and e["team"] == t),
                       key=lambda e: (e["period"], e["minute"], e["second"]))
        xs, ys, total = [0], [0.0], 0.0
        for e in shots:
            xs += [e["minute"], e["minute"]]
            ys += [total, total + e["shot"]["xg"]]
            total += e["shot"]["xg"]
            if e["shot"]["outcome"] == "Goal":
                ax.plot(e["minute"], total, "*", color=color, ms=13)
        xs.append(last)
        ys.append(total)
        ax.plot(xs, ys, color=color, lw=2, label=f"{t} (xG {total:.2f})")
    ax.set_xlabel("minute")
    ax.set_ylabel("cumulative xG")
    ax.set_title(f"xG timeline - {match['home_team']} {match['home_score']}-{match['away_score']} "
                 f"{match['away_team']} ({match['stage']})  * = goal", fontsize=10)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
