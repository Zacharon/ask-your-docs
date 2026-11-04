"""Paths and tuning constants, in one place."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"
EVAL_DIR = ROOT / "eval"
REPORTS_DIR = ROOT / "reports"
LOGS_DIR = ROOT / "logs"
INDEX_DIR = ROOT / ".index"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
# Small batches and two threads: the build machine had well under 2 GB of free memory.
EMBED_BATCH = 8
RERANK_BATCH = 4
THREADS = 2

RRF_K = 60  # The constant from the original reciprocal rank fusion paper.
CANDIDATES = 20  # How many fused results go to the reranker.
TOP_K = 10  # Depth of the ranked lists that the eval scores.

# Best cosine similarity below which the answer is "not found in the docs".
# Chosen by `python -m ask_your_docs calibrate` from eval/calibration.json only.
# tests/test_eval.py checks that this matches reports/calibration.json.
NOT_FOUND_THRESHOLD = 0.622

# Extractive answer shape: the best sentences from the top sections.
ANSWER_CHUNKS = 3
ANSWER_MAX_SENTENCES = 3
SENTENCE_MARGIN = 1.0  # Sentences from lower sections must be within this many logits of the best.


def model_cache_dir() -> Path:
    override = os.environ.get("ASK_YOUR_DOCS_MODEL_CACHE")
    return Path(override) if override else ROOT / ".model_cache"
