
import json
import re
from pathlib import Path

from pypdf import PdfReader


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT_DIR / "data" / "raw"
CORPUS_DIR = ROOT_DIR / "data" / "processed" / "corpus"

LAWS_PDF = RAW_DIR / "laws_of_the_game_2026_27.pdf"
STATSBOMB_README = RAW_DIR / "statsbomb_open_data_README.md"

CHUNK_SIZE = 1800
CHUNK_OVERLAP = 250


# ============================================================
# NETTOYAGE ET DÉCOUPAGE
# ============================================================

def clean_text(text: str) -> str:
    """Nettoie le texte tout en conservant les paragraphes."""

    text = text.replace("\x00", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Supprime les espaces multiples sans toucher aux retours à la ligne.
    text = re.sub(r"[ \t]+", " ", text)

    # Normalise les séparations entre paragraphes.
    text = re.sub(r"\n[ \t]*\n+", "\n\n", text)

    return text.strip()


def split_into_chunks(text: str):
    """
    Découpe un texte en chunks en privilégiant :
    1. Les fins de paragraphes.
    2. Les fins de phrases.
    3. Les espaces.

    Un chevauchement est conservé entre deux chunks.
    """

    text = clean_text(text)

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))

        if end < len(text):
            boundaries = [
                text.rfind("\n\n", start, end),
                text.rfind(". ", start, end),
                text.rfind("? ", start, end),
                text.rfind("! ", start, end),
                text.rfind(" ", start, end),
            ]

            boundary = max(boundaries)

            # Évite de produire des chunks trop courts.
            if boundary > start + CHUNK_SIZE // 2:
                end = boundary + 1

        chunk = text[start:end].strip()

        if chunk:
            chunks.append({
                "text": chunk,
                "start": start,
                "end": end,
            })

        if end >= len(text):
            break

        start = max(end - CHUNK_OVERLAP, start + 1)

    return chunks


# ============================================================
# EXTRACTION DU PDF IFAB
# ============================================================

def extract_pdf_pages(pdf_path: Path):
    """Extrait le texte du PDF en conservant les numéros de page."""

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF introuvable : {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")

        if text:
            pages.append({
                "page": page_number,
                "text": text,
            })

    return pages


def split_law_sections(pages):
    """
    Regroupe les pages par loi.

    Une loi peut s'étendre sur plusieurs pages.
    Les pages sans nouveau titre sont ajoutées à la section courante.
    Le texte précédant la première loi est conservé dans une section
    d'introduction.
    """

    sections = []
    current_title = "Introduction and general information"
    current_pages = []

    # Exemple reconnu :
    # Law 1 - The Field of Play
    # Law 12 – Fouls and Misconduct
    law_heading = re.compile(
        r"(?im)^\s*Law\s+(\d{1,2})\s*[-–—:]\s*([^\n]*)"
    )

    def save_current_section():
        """Enregistre la section courante si elle contient du texte."""

        nonlocal current_pages

        if current_pages:
            sections.append({
                "title": current_title,
                "pages": current_pages,
            })

        current_pages = []

    for page in pages:
        text = page["text"]
        matches = list(law_heading.finditer(text))

        # Aucun nouveau titre : la page continue la section actuelle.
        if not matches:
            current_pages.append(page)
            continue

        # Conserve le texte situé avant le premier titre détecté.
        first_match = matches[0]
        before = text[:first_match.start()].strip()

        if before:
            current_pages.append({
                "page": page["page"],
                "text": before,
            })

        save_current_section()

        # Traite chaque titre détecté sur la page.
        for index, match in enumerate(matches):
            law_number = int(match.group(1))
            law_title = match.group(2).strip()

            current_title = f"Law {law_number}"

            if law_title:
                current_title += f" - {law_title}"

            section_start = match.start()

            if index + 1 < len(matches):
                section_end = matches[index + 1].start()
            else:
                section_end = len(text)

            section_text = text[section_start:section_end].strip()

            if section_text:
                current_pages.append({
                    "page": page["page"],
                    "text": section_text,
                })

            # Si un autre titre apparaît sur la même page,
            # on sauvegarde la loi actuelle avant de passer à la suivante.
            if index + 1 < len(matches):
                save_current_section()

    # Sauvegarde la dernière section.
    save_current_section()

    # Regroupe les sections consécutives portant le même titre.
    merged = []

    for section in sections:
        if merged and merged[-1]["title"] == section["title"]:
            merged[-1]["pages"].extend(section["pages"])
        else:
            merged.append(section)

    return merged


def build_law_corpus():
    """Construit le corpus des Lois du jeu."""

    pages = extract_pdf_pages(LAWS_PDF)
    sections = split_law_sections(pages)

    records = []
    chunk_number = 0

    for section in sections:
        section_text_parts = []
        page_spans = []
        current_position = 0

        # Concatène les pages de la section en conservant
        # les positions permettant de retrouver les numéros de page.
        for page in section["pages"]:
            page_text = page["text"].strip()

            if not page_text:
                continue

            if section_text_parts:
                current_position += 2

            start = current_position
            section_text_parts.append(page_text)

            current_position += len(page_text)
            end = current_position

            page_spans.append({
                "page": page["page"],
                "start": start,
                "end": end,
            })

        full_text = "\n\n".join(section_text_parts)

        chunks = split_into_chunks(full_text)

        for chunk_index, chunk in enumerate(chunks, start=1):
            chunk_number += 1

            # Identifie les pages présentes dans le chunk.
            pages_in_chunk = [
                span["page"]
                for span in page_spans
                if (
                    span["end"] > chunk["start"]
                    and span["start"] < chunk["end"]
                )
            ]

            record_text = (
                f"Section: {section['title']}\n\n"
                f"{chunk['text']}"
            )

            records.append({
                "id": f"laws_{chunk_number:04d}",
                "source": "IFAB Laws of the Game 2026/27",
                "document": "laws_of_the_game_2026_27.pdf",
                "section": section["title"],
                "pages": pages_in_chunk,
                "chunk_index": chunk_index,
                "text": record_text,
            })

    return records


# ============================================================
# EXTRACTION DE LA DOCUMENTATION STATSBOMB
# ============================================================

def extract_statsbomb():
    """Découpe le README StatsBomb en conservant ses sections."""

    if not STATSBOMB_README.exists():
        raise FileNotFoundError(
            f"Documentation StatsBomb introuvable : {STATSBOMB_README}"
        )

    text = STATSBOMB_README.read_text(encoding="utf-8")
    text = clean_text(text)

    # Sépare le document à chaque titre Markdown.
    parts = re.split(r"(?m)(?=^#{1,3}\s+)", text)

    records = []
    chunk_number = 0

    for part in parts:
        part = part.strip()

        if not part:
            continue

        lines = part.splitlines()
        title = "General information"

        if lines and re.match(r"^#{1,3}\s+", lines[0]):
            title = re.sub(
                r"^#{1,3}\s+",
                "",
                lines[0],
            ).strip()

        chunks = split_into_chunks(part)

        for chunk_index, chunk in enumerate(chunks, start=1):
            chunk_number += 1

            records.append({
                "id": f"statsbomb_{chunk_number:04d}",
                "source": "StatsBomb Open Data documentation",
                "document": "statsbomb_open_data_README.md",
                "section": title,
                "chunk_index": chunk_index,
                "text": (
                    f"Section: {title}\n\n"
                    f"{chunk['text']}"
                ),
            })

    return records


# ============================================================
# SAUVEGARDE JSONL
# ============================================================

def save_jsonl(records, output_path: Path):
    """Enregistre un objet JSON par ligne."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


# ============================================================
# EXÉCUTION PRINCIPALE
# ============================================================

def main():
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    print("Extraction des documents...")

    laws = build_law_corpus()
    statsbomb = extract_statsbomb()

    save_jsonl(laws, CORPUS_DIR / "laws.jsonl")
    save_jsonl(statsbomb, CORPUS_DIR / "statsbomb.jsonl")

    law_sections = sorted(
        set(record["section"] for record in laws),
        key=lambda title: (
            int(re.search(r"Law (\d+)", title).group(1))
            if re.search(r"Law (\d+)", title)
            else 0
        ),
    )

    statsbomb_sections = sorted(
        set(record["section"] for record in statsbomb)
    )

    print("\n========== CORPUS RAG ==========")

    print("\nLOIS DU JEU")
    print(f"Nombre de chunks : {len(laws)}")
    print(f"Nombre de sections : {len(law_sections)}")

    for section in law_sections:
        print(f"  - {section}")

    print("\nSTATSBOMB")
    print(f"Nombre de chunks : {len(statsbomb)}")
    print(f"Nombre de sections : {len(statsbomb_sections)}")

    for section in statsbomb_sections[:10]:
        print(f"  - {section}")

    print("\nEXEMPLE DE CHUNK")
    if laws:
        print(f"Section : {laws[0]['section']}")
        print(f"Pages : {laws[0]['pages']}")
        print(f"Texte : {laws[0]['text'][:300]}...")

    print("\nFichiers enregistrés dans :", CORPUS_DIR)
    print("===============================\n")


if __name__ == "__main__":
    main()
