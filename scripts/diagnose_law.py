
from pathlib import Path
from pypdf import PdfReader

pdf = Path("data/raw/laws_of_the_game_2026_27.pdf")
reader = PdfReader(str(pdf))

# Pages physiques à examiner (numérotation à partir de 1)
pages_to_check = [1, 2, 3, 59, 60, 159, 160, 167, 168, 192, 193]

for number in pages_to_check:
    if number > len(reader.pages):
        continue

    text = reader.pages[number - 1].extract_text() or ""

    print(f"\n{'=' * 25} PAGE PDF {number} {'=' * 25}")
    print(text[:2500])
