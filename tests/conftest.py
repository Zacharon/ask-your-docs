import pytest
from fakes import HashEmbedder, OverlapReranker

from ask_your_docs import config
from ask_your_docs.corpus import load_corpus
from ask_your_docs.engine import Engine


@pytest.fixture
def engine():
    """The real pipeline on the real corpus, with test-only models and no download."""
    return Engine(load_corpus(config.CORPUS_DIR), HashEmbedder(), OverlapReranker())
