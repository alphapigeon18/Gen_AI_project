# Retrieval ablation

26 answerable questions (type in_docs), relevance = gold document + page.

| chunking | size | embedding model | search | chunks | Recall@1 | Recall@3 | Recall@5 | MRR | search (ms) | missed |
|---|---|---|---|---|---|---|---|---|---|---|
| structure | 1000 | multilingual-e5-small | dense | 434 | 0.65 | 0.85 | 0.85 | 0.72 | 1052 | L06, L12, F01, F02 |
| structure | 1000 | multilingual-e5-small | bm25 | 434 | 0.77 | 0.88 | 0.92 | 0.83 | 1 | F01, F02 |
| structure | 1000 | multilingual-e5-small | hybrid | 434 | 0.77 | 0.88 | 0.92 | 0.82 | 31 | F01, F02 |
| structure | 500 | multilingual-e5-small | dense | 834 | 0.69 | 0.85 | 0.92 | 0.78 | 33 | L06, F01 |
| structure | 500 | multilingual-e5-small | hybrid | 834 | 0.81 | 0.92 | 0.92 | 0.87 | 36 | F01, F02 |
| structure | 1800 | multilingual-e5-small | dense | 275 | 0.69 | 0.88 | 0.92 | 0.80 | 27 | L12, F02 |
| structure | 1800 | multilingual-e5-small | hybrid | 275 | 0.81 | 0.88 | 0.92 | 0.85 | 31 | F01, F02 |
| fixed | 1000 | multilingual-e5-small | dense | 426 | 0.69 | 0.88 | 0.88 | 0.78 | 27 | L06, L12, F02 |
| fixed | 1000 | multilingual-e5-small | hybrid | 426 | 0.73 | 0.85 | 0.92 | 0.81 | 31 | L12, F02 |
| structure | 1000 | paraphrase-multilingual-MiniLM-L12-v2 | dense | 434 | 0.62 | 0.81 | 0.88 | 0.72 | 182 | L03, L08, F01 |
| structure | 1000 | paraphrase-multilingual-MiniLM-L12-v2 | hybrid | 434 | 0.77 | 0.96 | 0.96 | 0.85 | 31 | F01 |

## Abstention threshold (best dense cosine in the top 5, e5-small)

| threshold | answerable questions kept | absent / off-topic blocked |
|---|---|---|
| 0.76 | 1.00 | 0.00 |
| 0.78 | 1.00 | 0.00 |
| 0.80 | 1.00 | 0.29 |
| 0.81 | 1.00 | 0.29 |
| 0.82 | 1.00 | 0.29 |
| 0.83 | 1.00 | 0.29 |
| 0.84 | 0.96 | 0.43 |
| 0.85 | 0.96 | 0.71 |

Best dense score per question:

- answerable: L01 0.872, L02 0.883, L03 0.867, L04 0.901, L05 0.893, L06 0.870, L07 0.881, L08 0.875, L09 0.895, L10 0.914, L11 0.896, L12 0.882, L13 0.883, L14 0.906, L15 0.879, L16 0.922, L17 0.906, L18 0.929, S01 0.873, S02 0.878, S03 0.893, S04 0.910, S05 0.880, S06 0.903, F01 0.857, F02 0.839
- absent / off-topic: A01 0.855, A02 0.840, A03 0.854, A04 0.835, A05 0.848, O01 0.789, O02 0.789
