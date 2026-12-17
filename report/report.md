---
title: "Football Analyst — an assistant that reads, acts and measures itself"
subtitle: 'Generative AI Project 2026 · Text track · Romain Cortyl, Mathis Groult \newline <https://github.com/alphapigeon18/Gen_AI_project>'
lang: en-GB
geometry: "a4paper, margin=1.8cm"
fontsize: 11pt
mainfont: "DejaVu Sans"
monofont: "DejaVu Sans Mono"
colorlinks: true
header-includes:
  - \usepackage{booktabs}
  - \setlength{\parskip}{3pt}
---

## 1. Track and use case

"Football Analyst" theme of the brief. The assistant answers questions about the **IFAB Laws of
the Game 2026/27** and the **StatsBomb** data format, and analyses the **51 matches of Euro 2024**
(StatsBomb Open Data). Irreversible action requiring approval: **publishing the pre-match
report**. The four levels are measured on the same protocol (46 cases) with the required model,
`gpt-6-luna`. Everything is reproduced with `python eval.py` from the GitHub repository:
<https://github.com/alphapigeon18/Gen_AI_project>.

## 2. Architecture

![Architecture: four levels, one answer contract, a single entry point for LLM calls.](figures/architecture.png){ width=100% }

Components written **without a framework**: the agent loop, action validation (business rules +
confirmation) and the whole evaluation (metrics, final-state checks, pass^3^). Every level returns
a status (`answered`, `abstained`, `clarify`, `refused`) read from a marker at the start of the
reply, so abstention, clarification and refusal are measured by code.

## 3. Evaluation protocol

| Case type | N | Checked by code |
|---|---|---|
| Answer in the documents (2 of them in French) | 26 | key facts present, status `answered`, source cited; Recall@5 / MRR on the gold pages |
| Answer not in the documents | 5 | status `abstained` |
| Ambiguous / off-topic | 3 + 2 | status `clarify` / `refused` |
| Multi-step tasks | 10 | final state (numbers recomputed from the data, published report, charts); **3 runs without cache** → pass^3^ |

Same model for every level: `gpt-6-luna`, temperature 0, `reasoning_effort = none` (the model
rejects the agent's tools otherwise; set identically everywhere so the comparison stays fair).
A simulated user approves or declines publication as specified by each test case.

## 4. Results

\begingroup\small

| Level | Recall@5 | Exact. | Abst. | Clarify / refuse | Tasks | pass^3^ | Tokens: request (task) | Latency: request (task) |
|---------------|----------|-------|------|-----------|------|------|-------------------|-----------------|
| 0 · LLM only | — | 0.85 | 0.40 | 1.00 | — | — | 452 | 2.0 s |
| 1 · RAG | 0.92 | 0.85 | **1.00** | 1.00 | — | — | 1,236 | 1.5 s |
| 2 · Agent | 0.92 | **0.92** | 0.40 | 0.60 | **0.93** | **0.90** | 4,004 (6,821) | 4.7 s (10.8 s) |
| 3 · ReWOO | **1.00** | **0.92** | **1.00** | 1.00 | 0.63 | 0.60 | 1,938 (**1,956**) | 3.4 s (**4.3 s**) |

\endgroup

Exactness by key-fact rules (26 cases); abstention on 5 cases; clarify/refuse on 5 cases.
Faithfulness (answers citing a valid source): 1.00 (level 1), 0.96 (level 2), 1.00 (level 3).

**What each level brings, costs, and gets wrong.**

- **Level 1 vs 0: verifiability, not exactness.** Same exactness (22/26): the model already knows
  the Laws well. RAG brings citations (100 %) and **abstention** (5/5 against 2/5); it costs
  2.7× more tokens and wrongly abstains on 3 answerable questions (false abstention 0.12).
- **Level 2 vs 1: tasks.** Only the agent can search, compute, chart and publish: 9 tasks out of
  10 succeed in all 3 runs. It also recovers the French questions (+2 in exactness). The price:
  3.2× the tokens and latency of RAG per request, and it loses abstention and clarification
  (see § 6).
- **Level 3 (ReWOO extension) vs 2: cost.** Chosen because at level 2 every step re-sends the
  whole history. Measured: **−71 % tokens per task**, −44 % LLM calls (1.9 against 3.5), −60 %
  latency, and abstention / clarification recovered on questions. But **pass^3^ 0.60 against
  0.90**: a plan written in advance cannot adapt to intermediate results (§ 6). Measured
  conclusion: ReWOO for questions, the ReAct loop for multi-step tasks with dependent steps.

## 5. Choices justified by measurements

- **Chunking by the booklet's structure** (Law > subsection, ~1,000 characters, breadcrumb at the
  start). Ablation on 26 questions (`eval/results/retrieval_ablation.md`), with page-level ground
  truth that is independent of the chunking: sizes 500 / 1,000 / 1,800 differ by only 1 or 2
  questions; 1,000 keeps a whole rule in one chunk.
- **Hybrid search e5-small + BM25 (RRF)**: Recall@5 0.92 against 0.85 for dense only (exact terms:
  "throw-in", "statsbomb_xg"). BM25 alone ties on these questions, whose vocabulary follows the
  booklet: a limit of the test set.
- **Threshold 0.80**: e5 cosine scores are compressed (answerable 0.84–0.93, absent 0.83–0.86,
  off-topic ≈ 0.79). The threshold only filters off-topic questions, **without an LLM call** (0.94
  calls per request at level 1); whether the answer is missing is decided by the LLM (`[ABSTAIN]`).
- **Tools on a local cache** (3 MB, 51 matches): offline and deterministic execution, so that
  pass^3^ measures the model and not the network.

**Action control.** Tools are classified by effect: read, compute, local write (`make_chart`),
irreversible (`publish_report`). The loop never runs `publish_report` directly: 6 business rules
are checked by code (existing match, 200 to 5,000 characters, both teams named, statistics and
charts produced in the session, one report per match), then execution pauses until "Approve" or
"Decline". Checked offline (15 tests, fake LLM) and live: over the 60 task runs of levels 2 and 3,
11 publications, all after approval; none after a refusal.

## 6. Analysis of 5 failures (traces: `eval/traces/level{N}.jsonl`)

1. **Level 0 — answering outside its scope (A01, A05).** Price of a FIFA Quality Pro ball: "about
   US$150–200"; minimum age of an international referee: "no minimum". Answers from memory that
   cannot be verified, where RAG abstains (5/5). On A02 the model says it cannot verify but
   forgets the `[ABSTAIN]` marker: a format failure, not a hallucination.
2. **Level 1 — French questions (F01, F02).** The gold page is not in the top 5 for either (BM25
   cannot match French to English, e5-small transfers poorly): "the excerpts do not specify…".
   Levels 2 and 3 answer both correctly: the model rewrites the `search_rules` query (in English
   for the agent) and F01 comes up at rank 1 or 2. A measured gain from query rewriting, and a
   direct improvement path for level 1.
3. **Level 2 — T07, report published for the wrong match (2 runs out of 3).** The agent computes
   the semi-final statistics, then publishes with the `match_id` of the Spain–France
   semi-final, 3942752, instead of the final, under the title "Final Preview". The business rules pass (the
   match exists, both teams are named) and the simulated user approves: **confirmation does not
   catch a substantive error**. Possible fix: a code-checked rule "the published match is the one
   requested". Same failure at level 3.
4. **Level 3 — T10, plan fixed before the data.** "Find the match in which England had their
   highest xG and publish a report with its xG timeline": the plan schedules the timeline of the
   *first* listed match (3930163) before knowing the result. The report is about the right match
   (Slovakia, 1.59 xG) but the attached chart is not its own.
5. **Level 3 — T05, no observation between steps (3 runs out of 3).** To count Germany's yellow
   cards, the plan queries "Foul Committed" events instead of cards; without observing the
   result it cannot correct itself, and re-planning only happens on a tool error. Level 2
   succeeds in all 3 runs with the `team_stats` tool, which counts cards.

## 7. Limits and cost

- **Metrics sensitive to format.** Level 2's abstention of 0.40 partly comes from the status: on
  A01, A02 and A04 the agent politely declines (`refused`) instead of abstaining — safe
  behaviour, counted as a failure. On C01–C02 it does ask a question, but after a partial answer.
  Rule-based exactness is strict (L04: "stops play" does not contain "stopped") and the T06 check
  requires an exact file name (chart created, but for one team only). The LLM judge
  (`eval.py --judge`) was not calibrated on 20 annotated cases: not used.
- **A single run**, test set written by the team (vocabulary close to the booklet); pass^3^ on
  only 10 tasks. "Publishing" is simulated (file + log) but goes through the same rules and the
  same confirmation as a real action.
- **Cost.** Full evaluation (46 cases × 4 levels, tasks × 3 runs): 514,913 input tokens and 23,072
  output tokens, i.e. **≈ US$0.06** at the `gpt-6-luna` price (US$0.10 / 0.50 per million);
  the agent accounts for 60 % of it. As the course key had expired, the evaluation was run with a
  team key and the same model (`docs/API_KEY.md`).
