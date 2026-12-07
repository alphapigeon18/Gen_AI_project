# Football Analyst — Generative AI Project 2026

An assistant that answers questions about the Laws of the Game and analyses Euro 2024 matches
(StatsBomb Open Data), built in four measured levels: LLM only, RAG, tool-using agent, extension.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then put the API key in .env
```

## Build the RAG corpus and index (once, no API key needed)

```bash
python data/download_docs.py          # StatsBomb documentation (PDF specs + README)
# + put laws_of_the_game_2026_27.pdf in data/raw/ (IFAB website)
python -m src.rag.build_corpus        # -> data/processed/corpus/chunks.jsonl
python -m src.rag.index "When is a player offside?"   # encodes the corpus once, then searches
```

## Project structure

```
data/            download_docs.py; raw/ and processed/ are git-ignored
src/
  llm.py         shared OpenAI client: calls, token count, latency, disk cache
  common.py      answer contract + status markers ([ABSTAIN], [CLARIFY], [OUT_OF_SCOPE])
  level0/        prompt only (prompt.py, level0.py)
  rag/           build_corpus.py (chunking), index.py (e5 + BM25 + RRF), rag.py (cited answer, abstention)
  agent/         level 2 (to do)
  extension/     level 3 (to do)
app.py           Streamlit interface (to do)
eval/            tests.jsonl, eval.py, metrics.py, retrieval_ablation.py, results/, traces/
tests/           offline unit tests (pytest, no API key)
docs/            PASSATION.md: what is done, choices, measurements, what is left
report/          report and figures
```

Every level exposes the same entry point (see `src/common.py`):
`answer(question) -> {answer, status, sources, tokens, latency, trace}`.

## Reproduce the results

```bash
python eval/retrieval_ablation.py     # retrieval choices (Recall@k, MRR), no API key
python eval/eval.py                   # results table of every level (needs the API key)
python -m pytest                      # offline tests
```

## Data sources

- Laws of the Game 2026/27, The IFAB — not redistributed (download it from theifab.com).
- StatsBomb Open Data (documentation and Euro 2024) — free for non-commercial use; data provided by StatsBomb.
