# Football Analyst — Generative AI Project 2026 (text track)

An assistant that answers questions about the Laws of the Game and analyses Euro 2024 matches
(StatsBomb Open Data), built in four measured levels on the same test protocol:

| Level | What | Code |
|---|---|---|
| 0 | LLM only, careful prompt (the baseline) | `src/level0/` |
| 1 | RAG: structure-aware chunks, e5 embeddings + BM25 (RRF), cited answer, abstention | `src/rag/` |
| 2 | Agent: 7 tools (JSON schemas), bounded loop written without a framework, business rules in code, confirmation before the irreversible action | `src/agent/` |
| 3 | Extension: ReWOO plan-then-execute (1 planning call, tools in parallel, 1 solving call), measured against level 2 | `src/extension/rewoo.py` |

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then put the API key in .env (never commit .env)
```

The course key for `gpt-6-luna` expired: the results in `eval/results/` were produced with the
same model, `gpt-6-luna`, on a team key (about 0.06 USD for the full evaluation). Details in
`docs/API_KEY.md`. Any OpenAI-compatible endpoint also works (`OPENAI_BASE_URL` in `.env`).

## Data (once, no API key needed)

```bash
python data/download_docs.py          # StatsBomb documentation (PDF specs + README)
# + put laws_of_the_game_2026_27.pdf in data/raw/ (IFAB website)
python -m src.rag.build_corpus        # -> data/processed/corpus/chunks.jsonl
python -m src.rag.index "When is a player offside?"   # encodes the corpus once, then searches
python -m src.agent.data              # Euro 2024 matches -> data/processed/statsbomb/ (already in the repo, 3 MB)
```

## Use it

```bash
streamlit run app.py                  # interface: level 0-3, answer, sources, costs, trace, confirmation
python -m src.agent.agent "Who scored the goals of the Euro 2024 final?"      # level 2 in a terminal
python -m src.extension.rewoo "Compare the xG of Spain and England in the final"
```

## Reproduce the results

```bash
python eval.py                        # THE results table: levels 0-3 on the 46 cases (needs the API key)
python eval.py --levels 2 3 --ids T01 T07 --trials 1     # quick, cheap check
python eval/retrieval_ablation.py     # retrieval choices (Recall@k, MRR), no API key
python eval/judge_calibration.py sample --level 1  # then label eval/judge_labels.jsonl by hand
python eval/judge_calibration.py score             # judge vs human agreement (kappa)
python -m pytest                      # offline tests (fake LLM, no API key)
```

No local install (e.g. a PC where `torch` DLLs are blocked)? `notebooks/run_colab.ipynb` runs the
whole chain on Google Colab: corpus, checks, quick tests, full evaluation, zip of the results.

Current results (`eval/results/results.md`, `gpt-6-luna`, reasoning effort `none`):

| Level | Recall@5 | Exactness | Abstention | Clarify / refuse | Task success | pass^3 | Tokens / task | Latency / task |
|---|---|---|---|---|---|---|---|---|
| 0 LLM only | - | 0.85 | 0.40 | 1.00 | - | - | - | - |
| 1 RAG | 0.92 | 0.85 | 1.00 | 1.00 | - | - | - | - |
| 2 Agent | 0.92 | 0.92 | 0.40 | 0.60 | 0.93 | 0.90 | 6,821 | 10.8 s |
| 3 ReWOO | 1.00 | 0.92 | 1.00 | 1.00 | 0.63 | 0.60 | 1,956 | 4.3 s |

Analysis, 5 failures and limits: `report/report.pdf`.

Outputs: `eval/results/results.md` (table), `eval/results/results_level{N}.jsonl` (raw answers and
per-case metrics), `eval/traces/level{N}.jsonl` (trace of every run: steps, tools, arguments,
tokens, latency). The interface appends its runs to `outputs/traces/ui.jsonl`.

### Test protocol (`eval/tests.jsonl`, 46 cases)

| Type | Cases | Checked by code |
|---|---|---|
| `in_docs` | 26 | key facts present, status `answered`, source cited; Recall@5 / MRR on gold pages |
| `absent` | 5 | status `abstained` |
| `ambiguous` / `off_topic` | 3 + 2 | status `clarify` / `refused` |
| `task` (multi-step) | 10 | final state checked by `eval/task_checks.py` (answer numbers recomputed from the data, `published.jsonl`, chart files); 3 runs without cache -> pass^3 |

## Project structure

```
app.py           Streamlit interface
eval.py          one-command entry point (-> eval/eval.py)
src/
  llm.py         shared OpenAI-compatible client: calls, token count, latency, disk cache
  common.py      answer contract + status markers ([ABSTAIN], [CLARIFY], [OUT_OF_SCOPE])
  level0/        prompt only
  rag/           build_corpus.py (chunking), index.py (e5 + BM25 + RRF), rag.py (cited answer, abstention)
  agent/         data.py (Euro 2024 cache), tools.py (7 tools, effects, business rules),
                 charts.py, agent.py (bounded loop, confirmation, traces)
  extension/     rewoo.py (planner / parallel worker / solver)
eval/            tests.jsonl, eval.py, metrics.py, task_checks.py, judge_calibration.py,
                 retrieval_ablation.py, results/, traces/
tests/           offline unit tests (pytest, fake LLM)
docs/            API_KEY.md: how the results were produced (course key expired)
report/          report (report.md -> report.pdf), video script, figures
```

### Agent tools, classified by effect

| Tool | Effect | Role |
|---|---|---|
| `search_rules` | read | RAG retrieval in the Laws / StatsBomb docs (tags S1, S2... to cite) |
| `find_matches` | read | Euro 2024 matches (id, date, stage, score) |
| `query_events` | read | filter the events of a match (goals, cards, substitutions...) |
| `team_stats` | compute | shots, xG, passes, possession, cards... of a match |
| `player_stats` | compute | per-player stats, one match or the whole tournament |
| `make_chart` | write_local (reversible) | shot map / xG timeline PNG |
| `publish_report` | **irreversible** | publishes the pre-match report: business rules checked by code, then the user must confirm |

Every level exposes the same entry point (see `src/common.py`):
`answer(question) -> {answer, status, sources, tokens, latency, trace}`.

## Data sources

- Laws of the Game 2026/27, The IFAB — not redistributed (download it from theifab.com).
- StatsBomb Open Data (documentation and Euro 2024 events) — free for non-commercial use; data provided by StatsBomb.
