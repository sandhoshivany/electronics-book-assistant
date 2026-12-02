# Retrieval Evaluation Report — Electronics Book Assistant

## Methodology

Both retrieval pipelines were evaluated on the exact same fixed set of 15 electronics questions grounded in both James M. Fiore textbooks (`data/evaluation/questions.json`):

- **Experiment A (Baseline — Vector-only):** `BAAI/bge-small-en-v1.5` normalized embeddings + FAISS `IndexFlatIP`, retrieving the top 5 chunks.
- **Experiment B (Improved — Hybrid + Reranking):** Vector search (top 15) + BM25Okapi keyword search (top 15) → Reciprocal Rank Fusion (`k = 60`) selecting top 15 unique candidates → `cross-encoder/ms-marco-MiniLM-L-6-v2` cross-encoder reranking selecting the final top 5 chunks.

**Metric Formula:**

$$\text{Top-5 Hit Rate} = \frac{\text{Questions with expected document & PDF page in Top 5}}{\text{Total Questions}} \times 100$$

## Summary Comparison

| Metric | Vector-only | Hybrid + Reranking |
|---|---:|---:|
| Questions tested | 15 | 15 |
| Top-5 hits | 15 | 15 |
| Top-5 hit rate | 100.00% | 100.00% |
| Top-1 hit rate | 73.33% | 60.00% |
| MRR@5 | 0.8333 | 0.7778 |

- **Top-5 Hit Rate Improvement:** `+0.00` percentage points

## Question-wise Comparison

| ID | Topic | Expected Textbook | Expected Page(s) | Vector-only Hit | Hybrid Hit | Vector Rank | Hybrid Rank |
|---|---|---|---|---|---|---|---|
| Q01 | Engineering Notation | DC Electrical Circuit Analysis: A Practical Approach | 14, 15 | Hit | Hit | 2 | 2 |
| Q02 | Charge and Current | DC Electrical Circuit Analysis: A Practical Approach | 34, 35 | Hit | Hit | 1 | 1 |
| Q03 | Energy and Voltage | DC Electrical Circuit Analysis: A Practical Approach | 36 | Hit | Hit | 1 | 1 |
| Q04 | Power and Efficiency | DC Electrical Circuit Analysis: A Practical Approach | 39, 40 | Hit | Hit | 4 | 3 |
| Q05 | Resistivity Formula | DC Electrical Circuit Analysis: A Practical Approach | 48 | Hit | Hit | 1 | 1 |
| Q06 | Resistor Color Code | DC Electrical Circuit Analysis: A Practical Approach | 54, 55 | Hit | Hit | 1 | 1 |
| Q07 | Ohm's Law | DC Electrical Circuit Analysis: A Practical Approach | 78, 79 | Hit | Hit | 1 | 1 |
| Q08 | Kirchhoff's Voltage Law & VDR | DC Electrical Circuit Analysis: A Practical Approach | 82, 83 | Hit | Hit | 1 | 1 |
| Q09 | Parallel Equivalent Resistance | DC Electrical Circuit Analysis: A Practical Approach | 112, 113 | Hit | Hit | 1 | 1 |
| Q10 | Kirchhoff's Current Law & CDR | DC Electrical Circuit Analysis: A Practical Approach | 115, 116 | Hit | Hit | 2 | 2 |
| Q11 | Maximum Power Transfer | DC Electrical Circuit Analysis: A Practical Approach | 188, 189 | Hit | Hit | 1 | 3 |
| Q12 | PN Junction Depletion Region | Semiconductor Devices: Theory and Application, 2E | 30, 31 | Hit | Hit | 1 | 2 |
| Q13 | Zener Diode | Semiconductor Devices: Theory and Application, 2E | 47, 48 | Hit | Hit | 1 | 1 |
| Q14 | Half-Wave Rectification | Semiconductor Devices: Theory and Application, 2E | 64, 65 | Hit | Hit | 1 | 1 |
| Q15 | BJT Voltage Divider Bias | Semiconductor Devices: Theory and Application, 2E | 123, 124 | Hit | Hit | 4 | 2 |

## Analysis & Observations

1. Both pipelines achieved **100.00% (15/15) Top-5 Hit Rate** across the fixed benchmark, showing that section-aware chunking and BGE embeddings consistently place supporting textbook pages in the top 5.
2. On **Top-1 Hit Rate** and **MRR@5**, Vector-only scored **73.33%** (MRR@5 = `0.8333`) vs **60.00%** (MRR@5 = `0.7778`) for Hybrid + Reranking. Inspecting `data/evaluation/results.json` reveals why: the lightweight MS-MARCO cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) occasionally ranked *Chapter Summary* or *Review Questions* chunks ahead of the main section explanation when the review question echoed the query wording (e.g., Q11 Maximum Power Transfer, Q15 BJT Voltage Divider Bias), while still keeping the primary section page inside the top 5.
3. On exact-value and table-lookup queries (e.g., resistivity of silver and copper at 20 °C), hybrid search + reranking promoted the exact Markdown resistivity table (PDF Page 49) from rank 3 (Vector-only) to rank 1.
4. Full per-question retrieval lists and scores are stored in `data/evaluation/results.json`.
