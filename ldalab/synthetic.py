"""Sampling corpora from the LDA generative story, so recovery can be measured.

Real text has no ground truth topics. A corpus drawn from the model itself
does, which turns "did inference work?" into a number: match learned topics to
the true ones and report the Jensen Shannon divergence of each pair.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .corpus import Corpus, Vocabulary


@dataclass
class SyntheticLDA:
    corpus: Corpus
    topics: np.ndarray  # K x V, rows sum to 1
    doc_topics: np.ndarray  # D x K, rows sum to 1
    assignments: list[np.ndarray]  # true z for every token


def block_topics(num_topics: int, words_per_topic: int, noise: float = 0.02) -> np.ndarray:
    """Topics that each own a contiguous block of words, plus a little shared mass.

    Handy for tests and visual demos because a correct answer is obvious when
    you print the top words.
    """
    vocab_size = num_topics * words_per_topic
    topics = np.full((num_topics, vocab_size), noise / vocab_size)
    for k in range(num_topics):
        topics[k, k * words_per_topic : (k + 1) * words_per_topic] += (1 - noise) / words_per_topic
    return topics / topics.sum(axis=1, keepdims=True)


def sample_corpus(
    topics: np.ndarray,
    num_docs: int,
    doc_length: int | tuple[int, int],
    alpha: float | np.ndarray = 0.1,
    seed: int | None = 0,
    vocab: Vocabulary | None = None,
) -> SyntheticLDA:
    """Run the LDA generative process.

    For every document draw theta ~ Dir(alpha); for every token draw
    z ~ Cat(theta) then w ~ Cat(topics[z]). ``doc_length`` is either fixed or
    an inclusive ``(low, high)`` range sampled uniformly.
    """
    rng = np.random.default_rng(seed)
    topics = np.asarray(topics, dtype=np.float64)
    k, v = topics.shape
    alpha_vec = np.full(k, alpha, dtype=np.float64) if np.isscalar(alpha) else np.asarray(alpha, dtype=np.float64)
    if vocab is None:
        vocab = Vocabulary([f"w{i:03d}" for i in range(v)])
    cdf = np.cumsum(topics, axis=1)
    docs, zs, thetas = [], [], []
    for _ in range(num_docs):
        n = doc_length if isinstance(doc_length, int) else int(rng.integers(doc_length[0], doc_length[1] + 1))
        theta = rng.dirichlet(alpha_vec)
        z = rng.choice(k, size=n, p=theta)
        u = rng.random(n)
        w = np.array([min(int(np.searchsorted(cdf[zi], ui, side="right")), v - 1) for zi, ui in zip(z, u)], dtype=np.int64)
        docs.append(w)
        zs.append(z.astype(np.int64))
        thetas.append(theta)
    return SyntheticLDA(Corpus(docs, vocab), topics, np.array(thetas), zs)


def random_topics(num_topics: int, vocab_size: int, beta: float = 0.05, seed: int | None = 0) -> np.ndarray:
    """K topic word distributions drawn from a sparse symmetric Dirichlet."""
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.full(vocab_size, beta), size=num_topics)
