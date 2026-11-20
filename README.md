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

## Project structure

```
data/            download scripts; raw/ and processed/ are git-ignored
src/
  llm.py         shared OpenAI client: calls, token count, latency, cache
  level0/        prompt only
  rag/           chunking, local embeddings, dense + BM25 search, cited answers, abstention
  agent/         tools (JSON schemas), bounded loop, action confirmation, JSONL traces
  extension/     level 3
app.py           Streamlit interface
eval/            tests.jsonl, eval.py, raw results and traces
report/          report and figures
```

Every level exposes the same entry point:
`answer(question) -> {answer, sources, tokens, latency, trace}`.

## Reproduce the results

```bash
python eval/eval.py
```

## Data sources

- Laws of the Game 2026/27, The IFAB — downloaded by script, not redistributed.
- StatsBomb Open Data (Euro 2024) — free for non-commercial use; data provided by StatsBomb.
