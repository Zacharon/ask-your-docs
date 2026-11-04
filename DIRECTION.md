# DIRECTION

The record of how this repository was directed and built.

## 1. Goal brief

The owner's spec, verbatim:

> rag — "Ask your docs, show your sources."
> Retrieval over a synthetic Markdown corpus (~20 docs you generate: fictional company handbook, runbooks, policies). Hybrid search (BM25 + embeddings), reranking, answers that cite file + section. Must run locally with one command. Include a 15-question eval set with expected sources and a script that reports retrieval hit-rate.

## 2. Decisions

The owner's "do all these" removed the restate-and-ask step, so these were not reviewed before the build. The orchestrating agent supplied design guidance (fastembed, RRF, extractive default, negative control); items marked *guidance* follow it.

| Decision | Alternatives | Why |
|---|---|---|
| Corpus of 20 Markdown docs for a fictional lantern company, labelled on the first line of each file | Fewer docs; real public docs | The brief requires synthetic data. Overlapping numbers and topics across docs give retrieval some distractors. |
| One chunk per heading, citation `file#github-style-slug` (*guidance*) | Fixed-size windows | A citation can name a section and work as an anchor. Sections here are short, so no second split is needed. |
| Eval questions committed before any retrieval code | Writing them after | Commit ef58e79 shows they were not tuned against results. |
| Own BM25, about 40 lines | `rank-bm25` | One less dependency. The formula is small and has tests. |
| Dependency: `fastembed` (*guidance*) | `sentence-transformers` | ONNX on CPU, no torch, much smaller install. |
| Dependency: `numpy` | Plain Python lists | Already pulled in by fastembed, and used directly for vectors. |
| Dev dependency: `pytest` | `unittest` | Fixtures and parametrize keep tests short. |
| Standard library `urllib` for the LLM slot | `openai` SDK | The builder rules ask for it, and it adds no dependency. |
| `BAAI/bge-small-en-v1.5` (*guidance*) | `all-MiniLM-L6-v2` | Small, and it loaded and ran here on the first attempt. Not compared with others. |
| Add the query prefix from the BGE model card | No prefix | fastembed 0.9.1 does not add it. Fixed before the first eval and not compared without it. |
| `Xenova/ms-marco-MiniLM-L-6-v2` reranker | `jina-reranker-v1-tiny-en`, larger models | Smallest offered. Jina tiny was looked at only for the not-found signal on the calibration set and did not separate better. No reranker was compared for ranking. |
| RRF with k=60, equal weights (*guidance*) | Weighted fusion | Standard default. The result is that hybrid scores below embeddings. It was left alone, since changing weights after seeing the eval would be tuning on it. |
| Best cosine similarity as the not-found signal | Reranker logit, sentence logit, AND/OR of both | Measured on the calibration set. Cross-encoder logit gave balanced accuracy 0.875 on the first set, cosine 1.0. On the larger set, cosine alone gave 0.781 and combinations did no better. |
| Separate calibration set for threshold and extraction settings | Tuning on the eval set | Keeps the eval set from being the thing being fit. See section 4 for how far that held. |
| Kept threshold 0.622 although 0.651 did better on the eval set | Switching back | The rule was that the calibration set chooses. Reported both in the README and left the choice to the owner. |
| Extractive answers by default, LLM only with `--llm` (*guidance*) | LLM by default | The demo must run without a model server. Sentences copied word for word cannot invent facts. |
| LLM answer without a valid citation is discarded | Show it with a warning | Fails toward the answer whose source is known. |
| Fake models live in `tests/`, not the package, and report writers check `is_real` | A `--offline` flag | The application cannot present the fakes as the real system. |
| Added metrics: expected fact in answer, off-target citations, Wilson interval, paired rerank comparison | Hit-rate and MRR only | Retrieval scores alone hid that answers were missing facts, and n=15 needs its uncertainty shown. |
| README result block checked against the report by a test | Pasting numbers | Numbers cannot drift from the report without a test failing. |
| Models in `.model_cache/` inside the repo, overridable by `ASK_YOUR_DOCS_MODEL_CACHE` | fastembed's default temp folder | Stays in the project and survives temp cleaning. |

## 3. Corrections

> **Status: no owner review of this code yet.** This repository was built by an AI agent from the brief above in one autonomous run. Entries below are real or absent. The owner adds entries as they review.

- The owner's "do all these" replaced the brief's restate-and-wait step, so the agent's restatement and uncertainties were not reviewed before the build.

## 4. What the AI got wrong

Real failures from this run, in order.

1. **Shell mistakes while writing files.** A long Bash heredoc holding the corpus failed with `unexpected EOF while looking for matching '`, so the corpus was written another way. Later a stray `cat >` left in a command waited on stdin until the 5-minute tool timeout, and had to be stopped and re-run.
2. **Progress-bar setting caused a warning.** Setting `HF_HUB_DISABLE_PROGRESS_BARS` produced a `huggingface_hub` `UserWarning` on every command. Removed.
3. **Wrong model size on disk.** `cache_size_mb` first reported 475.2 MB because it followed the cache's symlinks and counted files twice. Fixed to skip symlinks.
4. **Reranker logit as the not-found signal.** This was the first design. On the calibration set it scored balanced accuracy 0.875, with one answerable question at -9.57 and one unanswerable at -5.15. Replaced with cosine similarity before the first eval.
5. **Overfit threshold.** Cosine similarity separated the first calibration set perfectly, with a gap of 0.649 to 0.653, on 16 easy questions. On the eval questions the threshold 0.651 refused 6 of 15 answerable questions. The gap should have been read as luck, and the calibration questions had been easier than the eval questions.
6. **The fix did not help answerable questions.** A larger, harder calibration set gave 0.781 balanced accuracy and threshold 0.622. On the eval set, in-corpus answers stayed at 9 of 15, and near-miss refusals fell from 5 of 5 to 2 of 5. One question (q11) missed the threshold by less than 0.001. Hard paraphrases and near-misses overlap on this signal, and the problem is still open.
7. **Eval sets were looked at more than once.** The eval sets were meant to be seen once. The first run's failures prompted the changes above, so they were seen again on later runs. Retrieval numbers did not change between runs, as retrieval code did not change, but the extraction and threshold changes were made knowing those results.
8. **Assumed hybrid would beat embeddings alone.** It did not: see the README table. BM25 is weak on paraphrased questions and equal-weight RRF lets it pull results down.
9. **Reranker lost one question.** On q08 the right section was rank 4 in hybrid and fell out of the top 10 after reranking.
10. **Sentence selection missed facts and then over-padded.** The first version got 6 expected facts on the eval set, because the logit margin dropped useful sentences. Widening it produced answers with unrelated sentences, for example a database failover step in an answer about a card processor outage. Sentences from lower sections now have to score within 1 logit of the best. Answers still contain some off-target citations, which the report counts.
11. **Two tests were wrong.** With 256 hash buckets, `test_unrelated_question_is_refused_at_the_gate` failed because the fake embedder had hash collisions, so buckets went up to 4096. The negative control also asserted that the fake embedder beats random order, and it failed at 0.04 against 0.043, as a bag-of-words fake has no skill on paraphrases. That assertion was removed; the control checks BM25, where the eval can detect the break.
12. **One live LLM call failed and the error was lost.** The first `ask --llm` against local Ollama exited 1. The command had discarded stderr, so the cause is unknown. Three later calls worked. Another process may have been using the same Ollama server at the time, but that is a guess.

13. **Fictional names too close to real ones.** The payment runbook first named its processors after words used by real companies. Spotted on review and renamed. The eval numbers did not change.

**Independent review, 2026-11-04.** A different vendor's model (Grok 4.7) reviewed this repo, read-only, and returned CHANGES. It is a model review, not an owner review. Findings, each checked against the code and fixed by the orchestrating agent:

- The negative control for the not-found gate passed with the gate deleted, so it tested nothing. It now also asserts that refusals happen with the gate in place.
- A refused score could print as equal to its threshold ("0.622 is below the threshold 0.622"), because of rounding. Displayed scores now round down, so q11 and similar rows changed in the report.
- An LLM answer kept made-up citations in its text after dropping them from the citation list. They are now removed from both, with a test. The orchestrating agent's first version of this fix wrote a control character into the answer in place of the punctuation, and its test did not notice. A second review round caught that. The test now compares the whole cleaned text.
- The "verbatim" brief contained mojibake where the dash should be. Fixed.
- Noted as known limits, not changed: the expected-fact check is a loose substring, and one eval question and one calibration question share a target section.

The reviewer also tested whether hybrid scoring below embeddings alone was a bug. It reproduced the BM25 ranks and traced the fusion, and found this is how reciprocal rank fusion behaves here: a document ranked first by embeddings and absent from BM25's list scores below anything on both lists.

## 5. Verification

Each README claim and how it was checked. Commands run from the repo root.

| Claim | Command | Result |
|---|---|---|
| Result table, interval, rerank comparison, answer and refusal counts | `python -m ask_your_docs eval` | Writes `reports/eval_report.{json,md}`. README block compared by `tests/test_eval.py::test_readme_numbers_match_the_committed_report`. |
| Threshold value | `python -m ask_your_docs calibrate` | Writes `reports/calibration.json`. Compared with `config.py` by `test_threshold_constant_matches_the_committed_calibration`. |
| First-run numbers (0.651, 10 of 10, 9 of 15) | `git checkout 88a2216` then `python -m ask_your_docs eval` | Archived in `reports/first_run_eval_report.md`. Re-run at that commit in a fresh clone: same numbers, and `git status` stayed clean. |
| 20 documents, section count | `python -m ask_your_docs build --json` | Also `test_corpus_has_twenty_labelled_documents_and_unique_citations`. |
| Questions are paraphrases | `python -m pytest tests/test_corpus.py` | `test_questions_are_paraphrased_no_four_word_run_copied_from_the_source`. |
| Answers are copied sentences with real citations | `python -m pytest tests/test_answer.py` | Uses fake models. The demo checks citations with the real ones. |
| Eval detects broken retrieval | `python -m pytest tests/test_eval.py -k negative_control` | Shuffled BM25 lowers MRR and hit@5. Removing the threshold gives zero refusals. |
| Demo fails on a made-up citation | `python -m pytest tests/test_cli.py -k fabricated` | Exit code 1. |
| Real models load and run | `python demo.py` | Ran here with both models. See fresh-clone results below. |
| LLM adapter with stub server | `python -m pytest tests/test_llm.py` | Passes. |
| LLM adapter live | `LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=gemma2:2b python -m ask_your_docs ask "How many paid sick days do I get?" --llm` | Run by hand on one 1.6 GB local model. Returned `10 [handbook/time-off.md#sick-days]`, and `35 days [policies/data-retention.md#backups]` for the snapshot question. See section 4 item 12. Not an evaluation. |
| CI | GitHub Actions run 41886602444 | GitHub Actions first passed on 2026-11-04 at commit 847ccbf, on Python 3.11 and 3.13 on ubuntu-latest. |

Numbers quoted from the exploration in sections 2 and 4 (0.875, the 0.649 to 0.653 gap, combined signals, extraction settings) came from throwaway scripts that are not in the repo. They do not appear in the README.

**Fresh-clone check, on Windows 10 at commit 982de4d.** Cloned to a new temp folder, made a new venv, ran `pip install -r requirements.txt`, `python demo.py`, then installed `requirements-dev.txt` and ran `python -m pytest`.

| Python | Install | Demo | Tests | `git status` after demo |
|---|---|---|---|---|
| 3.11.15 | ok | exit 0, models downloaded | 69 passed | clean |
| 3.13.15 | ok | exit 0, models downloaded | 69 passed | clean |

A clean `git status` means the committed reports and query log came out byte for byte the same. The only commit after that check changes this file. At that point Ubuntu had not been run. See the Linux check below and the CI row above.

**Linux check, 2026-11-04.** The orchestrating agent ran a clean clone on Ubuntu under WSL with Python 3.12.3: 69 tests passed. The demo was not run there, so the real-model numbers have only been produced on Windows. This is not GitHub Actions, and the CI matrix versions (3.11, 3.13) have not run on Linux.

## 6. Out of scope

- **PDF or HTML parsing, incremental indexing.** The brief asks for Markdown, and re-embedding 20 docs is quick enough.
- **Evaluating generated answers.** It would need a judged answer set and a stable model. The eval scores retrieval and extractive answers only.
- **Comparing embedders and rerankers.** Picking among them on these 15 questions would be overfitting.
- **A server or UI.** The CLI with `--json` serves both people and agents.
- **Access control per document.** The corpus has no real users or permissions.
