"""Download the public documents used as the RAG corpus.

    python data/download_docs.py

- StatsBomb Open Data documentation (README + the PDF specifications in the
  `doc/` folder of the open-data repository, now hosted under hudl/open-data).
- The IFAB Laws of the Game PDF is NOT downloaded automatically (the IFAB site
  serves it behind a viewer): put `laws_of_the_game_2026_27.pdf` in data/raw/
  by hand (https://www.theifab.com/laws-of-the-game-documents/).

Files go to data/raw/, which is git-ignored (we do not redistribute them).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent / "raw"
SB_DIR = RAW_DIR / "statsbomb_docs"

BASE = "https://raw.githubusercontent.com/hudl/open-data/master/"
STATSBOMB_FILES = {
    "README.md": "README.md",
    "Open Data Competitions v2.0.0.pdf": "doc/Open%20Data%20Competitions%20v2.0.0.pdf",
    "Open Data Matches v3.0.0.pdf": "doc/Open%20Data%20Matches%20v3.0.0.pdf",
    "Open Data Lineups v2.0.0.pdf": "doc/Open%20Data%20Lineups%20v2.0.0.pdf",
    "Open Data Events v4.0.0.pdf": "doc/Open%20Data%20Events%20v4.0.0.pdf",
    "Open Data 360 Frames v1.0.0.pdf": "doc/Open%20Data%20360%20Frames%20v1.0.0%20(1).pdf",
}


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  already there: {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as resp:
        dest.write_bytes(resp.read())
    print(f"  downloaded {dest.name} ({dest.stat().st_size // 1024} KB)")


def main() -> None:
    print("StatsBomb Open Data documentation ->", SB_DIR)
    for name, path in STATSBOMB_FILES.items():
        download(BASE + path, SB_DIR / name)

    laws = RAW_DIR / "laws_of_the_game_2026_27.pdf"
    print("IFAB Laws of the Game:", "OK" if laws.exists() else f"MISSING, place it at {laws}")


if __name__ == "__main__":
    main()
