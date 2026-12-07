"""Build the RAG corpus: extract, clean and chunk the source documents.

    python -m src.rag.build_corpus                 # default settings
    python -m src.rag.build_corpus --chunk-size 600 --strategy fixed

Replaces the first attempt (src/rag/prepare_corpus.py), whose Law detection
only worked on 2 pages out of 3: 105 of its 173 chunks ended up in
"Introduction" and Law 11 swallowed the end of the book.

Chunking strategy ("structure", default)
----------------------------------------
The IFAB booklet has a stable layout that we use instead of a blind window:
  * every odd page carries a footer  "Laws of the Game 2026/27 | Law 12 | Fouls
    and Misconduct" (or "| VAR protocol", "| Glossary", ...). It gives the
    section of the page; even pages inherit the section of the previous page.
  * inside a Law, numbered headings "1. Direct free kick", "2. Indirect free
    kick"... delimit the sub-sections (the paragraphs the Laws refer to).
We cut first by section, then by sub-section, and only then by size
(~CHUNK_SIZE characters, cut on paragraph / sentence boundaries, with
overlap). Each chunk is prefixed with its breadcrumb
("Law 12 - Fouls and Misconduct > 1. Direct free kick") so that both BM25 and
the embedding model see the Law number and title, which questions often name.

"fixed" strategy: plain sliding window over the whole text of each document
(kept only as a baseline for the chunking ablation, see eval/retrieval_ablation.py).

Output: data/processed/corpus/chunks.jsonl, one JSON object per chunk:
  {id, doc, source, section, subsection, pages, text}
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed" / "corpus"
LAWS_PDF = RAW_DIR / "laws_of_the_game_2026_27.pdf"
SB_DIR = RAW_DIR / "statsbomb_docs"
SB_README_FALLBACK = RAW_DIR / "statsbomb_open_data_README.md"

CHUNK_SIZE = 1000      # characters (~200-250 tokens): one or two paragraphs of a Law
CHUNK_OVERLAP = 150

LAWS_SOURCE = "IFAB Laws of the Game 2026/27"
SB_SOURCE = "StatsBomb Open Data documentation"

FOOTER_RE = re.compile(r"Laws of the Game 2026/27\s*\|\s*(.+?)\s*$", re.M)
SUBSECTION_RE = re.compile(r"^\s*(\d{1,2})\.\s+([A-Z][^\n]{2,70}?)\s*$")
# In "Law changes 2026/27" items are introduced by "Law 12 – Fouls and Misconduct (p. 120)".
CHANGE_HEADING_RE = re.compile(r"^\s*(Law \d{1,2}\s*[–-]\s*[^\n]{3,60}\(p\.[^\n]*\))\s*$")
MIN_BODY_CHARS = 60    # drop page-number / title-only fragments
# Pages without useful text: cover, credits, table of contents, blank "Notes" pages.
SKIP_SECTIONS = {"Contents", "Notes"}
FIRST_CONTENT_PAGE = 9


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #

def clean(text: str) -> str:
    text = text.replace("\x00", " ").replace("\u2002", " ").replace("\u00a0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def unwrap(text: str) -> str:
    """Join the hard line-wraps of the PDF, keep bullets and paragraph breaks."""
    text = re.sub(r"\n(?!\s*(•|\n|[a-z]\.\s|\d{1,2}\.\s))", " ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def split_by_size(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Sliding window that prefers to cut at a paragraph, sentence, bullet or space."""
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            for sep in ("\n\n", ".\n", ". ", "\n• ", "\n", " "):
                cut = window.rfind(sep)
                if cut > size // 2:
                    end = start + cut + len(sep)
                    break
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        # restart on a word boundary
        nxt = text.find(" ", start)
        if 0 <= nxt - start < 40:
            start = nxt + 1
    return [c for c in chunks if c]


# --------------------------------------------------------------------------- #
# IFAB Laws of the Game
# --------------------------------------------------------------------------- #

def _normalise_section(raw: str) -> str:
    """'Law 12  |  Fouls and Misconduct' -> 'Law 12 - Fouls and Misconduct'."""
    parts = [p.strip() for p in raw.split("|") if p.strip()]
    return " - ".join(parts)


def read_law_pages(pdf_path: Path = LAWS_PDF) -> list[dict]:
    """Return [{page, section, text}] with the footer removed and the section resolved."""
    reader = PdfReader(str(pdf_path))
    pages, current = [], None
    for number, page in enumerate(reader.pages, start=1):
        text = clean(page.extract_text() or "")
        footers = FOOTER_RE.findall(text)
        if footers:
            current = _normalise_section(footers[-1])
            text = FOOTER_RE.sub("", text)
        # Divider pages ("Law\n12", "Video assistant referee (VAR) protocol") open a new
        # section but hold no content; the footer of the next page names it.
        text = re.sub(r"^\d{1,3}(?=\D)", "", text, count=1).strip()  # leading page number
        if number < FIRST_CONTENT_PAGE or current is None or len(text) < 40:
            continue
        if current in SKIP_SECTIONS:
            continue
        pages.append({"page": number, "section": current, "text": text})
    # Even pages are read before the odd page carrying the footer of a NEW section:
    # e.g. page 58 is the "Law 3" divider (skipped) and page 59 has the Law 3 footer,
    # but page 56 (Law 2, no footer) correctly inherits "Law 2" from page 55.
    _fix_first_pages_of_sections(pages)
    return pages


def _fix_first_pages_of_sections(pages: list[dict]) -> None:
    """A page without footer that directly follows a divider belongs to the next section."""
    # The only content pages without a footer are even pages; they inherit from the
    # previous page, which is right except when the previous content page is in an
    # earlier section and the next page is in a new one with a gap (divider) between.
    for i in range(1, len(pages) - 1):
        prev, cur, nxt = pages[i - 1], pages[i], pages[i + 1]
        if (cur["section"] == prev["section"] and nxt["section"] != prev["section"]
                and cur["page"] - prev["page"] > 1 and nxt["page"] - cur["page"] == 1):
            cur["section"] = nxt["section"]


def _strip_title_lines(text: str, section: str) -> str:
    """Remove the big section title printed in the margin (e.g. 'Fouls and Misconduct')."""
    title_words = set(re.findall(r"[a-z’']+", section.lower()))
    lines = text.split("\n")
    while lines:
        words = set(re.findall(r"[a-z’']+", lines[-1].lower()))
        if words and words <= title_words | {"and", "the", "of", "in", "out", "law"}:
            lines.pop()
        else:
            break
    return "\n".join(lines).strip()


def law_units(pages: list[dict]) -> list[dict]:
    """Group pages into (section, subsection) units, keeping track of page numbers."""
    units: list[dict] = []
    current = None
    last_num = 0
    for p in pages:
        text = _strip_title_lines(p["text"], p["section"])
        if current is None or current["section"] != p["section"]:
            current = {"section": p["section"], "subsection": "", "pages": [], "lines": []}
            units.append(current)
            last_num = 0
        for line in text.split("\n"):
            ch = CHANGE_HEADING_RE.match(line) if p["section"].startswith("Law changes") else None
            if ch:
                last_num = 0
                current = {"section": p["section"], "subsection": ch.group(1).strip(),
                           "pages": [p["page"]], "lines": []}
                units.append(current)
                continue
            m = SUBSECTION_RE.match(line)
            # A heading must follow the numbering (1, 2, 3...) and look like a title.
            if m and int(m.group(1)) == last_num + 1 and not line.rstrip().endswith((",", ";", ":")):
                last_num = int(m.group(1))
                current = {"section": p["section"], "subsection": f"{m.group(1)}. {m.group(2).strip()}",
                           "pages": [p["page"]], "lines": []}
                units.append(current)
                continue
            if p["page"] not in current["pages"]:
                current["pages"].append(p["page"])
            current["lines"].append((p["page"], line))
    return [u for u in units if any(l.strip() for _, l in u["lines"])]


def build_law_chunks(strategy: str = "structure", size: int = CHUNK_SIZE,
                     overlap: int = CHUNK_OVERLAP) -> list[dict]:
    pages = read_law_pages()
    records = []
    if strategy == "fixed":
        # Baseline: one long text, page boundaries tracked by offsets.
        full, spans = "", []
        for p in pages:
            start = len(full)
            full += p["text"] + "\n\n"
            spans.append((start, len(full), p["page"], p["section"]))
        pos = 0
        for chunk in split_by_size(full, size, overlap):
            s = full.find(chunk[:50], max(pos - overlap - 50, 0))
            e = s + len(chunk)
            pos = e
            hit = [sp for sp in spans if sp[1] > s and sp[0] < e]
            records.append(_rec("laws", len(records), LAWS_SOURCE, hit[0][3] if hit else "",
                                "", [h[2] for h in hit], chunk))
        return records

    for unit in law_units(pages):
        crumb = unit["section"] + (f" > {unit['subsection']}" if unit["subsection"] else "")
        # Rebuild the unit text, remembering the page of each line.
        text, line_pages = "", []
        for page, line in unit["lines"]:
            line_pages.append((len(text), page))
            text += line + "\n"
        pos = 0
        for chunk in split_by_size(text, size, overlap):
            s = text.find(chunk[:50], max(pos - overlap - 50, 0))
            e = s + len(chunk)
            pos = e
            chunk_pages = sorted({pg for off, pg in line_pages if s - 200 <= off < e}) or unit["pages"][:1]
            chunk_pages = [pg for pg in chunk_pages if pg in unit["pages"]] or unit["pages"][:1]
            body = unwrap(chunk)
            if len(body) < MIN_BODY_CHARS:
                continue
            records.append(_rec("laws", len(records), LAWS_SOURCE, unit["section"],
                                unit["subsection"], chunk_pages, f"{crumb}\n{body}"))
    return records


# --------------------------------------------------------------------------- #
# StatsBomb documentation
# --------------------------------------------------------------------------- #

def _flatten_table_text(text: str) -> str:
    """pypdf returns spec tables one cell per line: join short lines into sentences."""
    out, buf = [], []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        buf.append(line)
        if line.endswith((".", ":", "?")) and len(" ".join(buf)) > 60:
            out.append(" ".join(buf))
            buf = []
    if buf:
        out.append(" ".join(buf))
    return "\n".join(out)


def build_statsbomb_chunks(size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    records = []
    pdfs = sorted(SB_DIR.glob("*.pdf")) if SB_DIR.exists() else []
    for pdf in pdfs:
        title = re.sub(r"\s+v[\d.]+.*$", "", pdf.stem)  # "Open Data Events"
        reader = PdfReader(str(pdf))
        for number, page in enumerate(reader.pages, start=1):
            text = _flatten_table_text(clean(page.extract_text() or ""))
            for chunk in split_by_size(text, size, overlap):
                if len(chunk) < MIN_BODY_CHARS:
                    continue
                records.append(_rec("statsbomb", len(records), SB_SOURCE, f"StatsBomb {title}",
                                    "", [number], f"StatsBomb {title} specification (p. {number})\n{chunk}",
                                    doc=pdf.name))
    readme = SB_DIR / "README.md" if (SB_DIR / "README.md").exists() else SB_README_FALLBACK
    if readme.exists():
        text = clean(readme.read_text(encoding="utf-8"))
        for part in re.split(r"(?m)^(?=#{1,3}\s)", text):
            part = part.strip()
            if not part:
                continue
            head = re.match(r"#{1,3}\s+(.+)", part)
            sub = head.group(1).strip() if head else "StatsBomb Open Data"
            for chunk in split_by_size(part, size, overlap):
                records.append(_rec("statsbomb", len(records), SB_SOURCE, "StatsBomb Open Data README",
                                    sub, [], f"StatsBomb Open Data README > {sub}\n{chunk}",
                                    doc="README.md"))
    return records


# --------------------------------------------------------------------------- #

def _rec(prefix, i, source, section, subsection, pages, text, doc=None) -> dict:
    return {
        "id": f"{prefix}_{i:04d}",
        "doc": doc or LAWS_PDF.name,
        "source": source,
        "section": section,
        "subsection": subsection,
        "pages": pages,
        "text": text.strip(),
    }


def build_corpus(strategy: str = "structure", size: int = CHUNK_SIZE,
                 overlap: int = CHUNK_OVERLAP) -> list[dict]:
    return build_law_chunks(strategy, size, overlap) + build_statsbomb_chunks(size, overlap)


def save_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_chunks(path: Path | None = None) -> list[dict]:
    path = path or OUT_DIR / "chunks.jsonl"
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strategy", choices=["structure", "fixed"], default="structure")
    ap.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    ap.add_argument("--overlap", type=int, default=CHUNK_OVERLAP)
    ap.add_argument("--out", type=Path, default=OUT_DIR / "chunks.jsonl")
    args = ap.parse_args()

    records = build_corpus(args.strategy, args.chunk_size, args.overlap)
    save_jsonl(records, args.out)

    from collections import Counter
    sections = Counter(r["section"] for r in records)
    lengths = sorted(len(r["text"]) for r in records)
    print(f"{len(records)} chunks -> {args.out}")
    print(f"length (chars): min {lengths[0]}, median {lengths[len(lengths) // 2]}, max {lengths[-1]}")
    for sec, n in sections.items():
        print(f"  {n:4d}  {sec}")


if __name__ == "__main__":
    main()
