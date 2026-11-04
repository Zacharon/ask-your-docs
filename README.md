# ask-your-docs

Work in progress. All data is synthetic. Code written by an AI agent under the owner's direction.

First eval run, unedited:

<!-- results:start -->
Corpus: 20 synthetic documents, 125 sections. Eval: 15 questions, 6 marked hard. MRR is cut off at rank 10.
Models: `BAAI/bge-small-en-v1.5` and `Xenova/ms-marco-MiniLM-L-6-v2`.

| Retrieval mode | hit@1 | hit@3 | hit@5 | MRR |
|---|---:|---:|---:|---:|
| bm25 | 0.067 | 0.400 | 0.467 | 0.210 |
| embeddings | 0.533 | 0.800 | 0.933 | 0.695 |
| hybrid | 0.200 | 0.600 | 0.733 | 0.431 |
| hybrid+rerank | 0.733 | 0.867 | 0.933 | 0.802 |
| random order (control) | 0.009 | 0.031 | 0.052 | 0.028 |

- 95% Wilson interval on the hybrid+rerank hit@3: 0.621 to 0.963.
- Rerank against plain hybrid, per question: 10 improved, 1 worsened, 4 unchanged.
- Not-found threshold: 0.651 (best cosine similarity, picked on the separate calibration set).
- In-corpus questions answered: 9 of 15. Answers citing an expected source: 8. Answers containing the expected fact: 6.
- Out-of-corpus questions refused: 10 of 10. Near-miss questions refused: 5 of 5.
<!-- results:end -->
