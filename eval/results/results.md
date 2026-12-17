# Results

- Model that produced these numbers: `gpt-6-luna` (endpoint `api.openai.com`, reasoning effort `none`)
- Run date: 2026-12-17 14:36

| level | recall@5 | mrr | exactness_rules | exactness_judge | cited | abstention | clarify_refuse | false_abstention | task_success | pass^3 | tokens_per_request | llm_calls_per_request | latency_s | tokens_per_task | llm_calls_per_task | latency_task_s | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| level 0 - LLM only | - | - | 0.85 | - | - | 0.40 | 1.00 | 0.04 | - | - | 451.86 | 1 | 2.01 | - | - | - | 0 |
| level 1 - RAG | 0.92 | 0.82 | 0.85 | - | 1.00 | 1.00 | 1.00 | 0.12 | - | - | 1236.36 | 0.94 | 1.47 | - | - | - | 0 |
| level 2 - agent | 0.92 | 0.83 | 0.92 | - | 0.96 | 0.40 | 0.60 | 0.00 | 0.93 | 0.90 | 4003.75 | 1.97 | 4.67 | 6821.47 | 3.47 | 10.79 | 0 |
| level 3 - ReWOO | 1.00 | 0.87 | 0.92 | - | 1.00 | 1.00 | 1.00 | 0.00 | 0.63 | 0.60 | 1937.64 | 1.78 | 3.38 | 1955.83 | 1.93 | 4.32 | 0 |

## Measured tokens and projected cost

Tokens are measured on this run. The cost is a projection: measured tokens x the gpt-6-luna price (0.10 / 0.50 USD per million tokens in / out).

| level | tokens in | tokens out | projected cost (USD) |
|---|---|---|---|
| level 0 - LLM only | 14570 | 1697 | 0.0023 |
| level 1 - RAG | 43115 | 1394 | 0.0050 |
| level 2 - agent | 340635 | 8144 | 0.0381 |
| level 3 - ReWOO | 116593 | 11837 | 0.0176 |
