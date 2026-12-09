import json
import math

import numpy as np
import pytest

from ldalab import (
    Corpus,
    block_topics,
    document_completion_perplexity,
    fold_in,
    npmi_coherence,
    sample_corpus,
    tokenize,
    topic_diversity,
    umass_coherence,
)
from ldalab.cli import main
from ldalab.corpus import Vocabulary


def test_tokenize_drops_stopwords_short_tokens_and_punctuation():
    assert tokenize("The Kernel's scheduler, and THE kernel!  a ok") == ["kernel's", "scheduler", "kernel"]


def test_corpus_pruning_and_ordering():
    toks = [["apple", "pear", "fig"], ["apple", "pear"], ["apple", "kiwi"], ["apple", "pear", "plum"]]
    c = Corpus.from_token_lists(toks, min_df=2, max_df_ratio=0.9)
    # apple is in every document (above 90%), singletons fall under min_df
    assert c.vocab.words == ["pear"]
    assert c.num_docs == 3  # the kiwi document became empty and was dropped
    full = Corpus.from_token_lists(toks)
    assert full.vocab.words[:2] == ["apple", "pear"]
    assert full.vocab.id("plum") is not None and full.vocab.id("mango") is None


def test_bow_and_document_frequency():
    c = Corpus([np.array([2, 0, 2, 2]), np.array([1, 2])], Vocabulary(["a", "b", "c"]))
    (ids0, cts0), (ids1, cts1) = c.bow()
    assert ids0.tolist() == [0, 2] and cts0.tolist() == [1.0, 3.0]
    assert ids1.tolist() == [1, 2] and cts1.tolist() == [1.0, 1.0]
    assert c.doc_frequencies().tolist() == [1, 1, 2]
    assert c.num_tokens == 6


def test_split_is_a_partition():
    data = sample_corpus(block_topics(2, 5), num_docs=50, doc_length=10, seed=0)
    train, test = data.corpus.split(0.2, seed=1)
    assert train.num_docs == 40 and test.num_docs == 10
    assert train.vocab is test.vocab


def _toy():
    # documents over words 0..3
    docs = [np.array(d) for d in ([0, 1], [0, 1, 2], [0, 2], [3], [1, 3])]
    return Corpus(docs, Vocabulary(list("abcd")))


def test_umass_matches_hand_computation():
    corpus = _toy()
    phi = np.array([[0.5, 0.3, 0.2, 0.0]])  # top 3 words ranked 0, 1, 2
    # D(0)=3 D(1)=3 D(0,1)=2 D(0,2)=2 D(1,2)=1
    expected = math.log(3 / 3) + math.log(3 / 3) + math.log(2 / 3)
    assert umass_coherence(phi, corpus, n=3)[0] == pytest.approx(expected)


def test_npmi_matches_hand_computation():
    corpus = _toy()
    phi = np.array([[0.6, 0.0, 0.0, 0.4]])  # top words 0 and 3 never co occur
    assert npmi_coherence(phi, corpus, n=2)[0] == pytest.approx(-1.0)
    phi = np.array([[0.6, 0.4, 0.0, 0.0]])
    pab, pa, pb = 2 / 5, 3 / 5, 3 / 5
    expected = math.log(pab / (pa * pb)) / -math.log(pab)
    assert npmi_coherence(phi, corpus, n=2)[0] == pytest.approx(expected)


def test_topic_diversity():
    phi = np.array([[0.4, 0.3, 0.2, 0.1], [0.4, 0.3, 0.1, 0.2]])
    assert topic_diversity(phi, n=2) == pytest.approx(0.5)
    assert topic_diversity(np.eye(4), n=1) == pytest.approx(1.0)


def test_true_topics_beat_uniform_on_document_completion():
    truth = block_topics(3, 8, noise=0.05)
    data = sample_corpus(truth, num_docs=40, doc_length=40, alpha=0.2, seed=2)
    alpha = np.full(3, 0.2)
    infer = lambda d: fold_in(truth, alpha, d, iterations=20, burn_in=5, seed=0)  # noqa: E731
    good = document_completion_perplexity(truth, infer, data.corpus)
    flat = np.full_like(truth, 1 / truth.shape[1])
    bad = document_completion_perplexity(flat, infer, data.corpus)
    assert bad == pytest.approx(truth.shape[1], rel=1e-9)
    assert good < 0.6 * bad


def test_cli_demo_and_fit(tmp_path, capsys):
    assert main(["demo", "--docs", "40", "--iters", "10", "--topics", "3", "--restarts", "1"]) == 0
    assert "mean JS to truth" in capsys.readouterr().out

    rng = np.random.default_rng(0)
    themes = [
        "kernel scheduler process thread memory paging interrupt",
        "pasta garlic olive basil tomato oven simmer",
        "goalkeeper striker penalty league referee stadium transfer",
    ]
    lines = []
    for _ in range(60):
        words = themes[rng.integers(3)].split()
        lines.append(" ".join(rng.choice(words, size=15)))
    path = tmp_path / "docs.txt"
    path.write_text("\n".join(lines))
    assert main(["fit", str(path), "-k", "3", "--iters", "30", "--min-df", "1", "--max-df", "1.0", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["docs"] == 60 and len(result["topics"]) == 3
    tops = [set(t["top_words"][:5]) for t in result["topics"]]
    for theme in themes:
        assert any(len(top & set(theme.split())) >= 4 for top in tops)
    assert result["heldout_perplexity"] < 10
