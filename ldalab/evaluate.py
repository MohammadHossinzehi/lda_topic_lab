"""Ways to tell whether a topic model is any good.

* ``document_completion_perplexity``: estimate theta from the first half of
  each held out document, score the second half. Unlike scoring the whole
  document with a theta fitted on it, this never lets the model peek at the
  words it is graded on (Wallach et al., 2009 discuss why that matters).
* ``umass_coherence`` (Mimno et al., 2011) and ``npmi_coherence``
  (Bouma, 2009; Roeder et al., 2015): co occurrence based scores that track
  human judgements of topic quality much better than perplexity does.
* ``topic_diversity``: fraction of unique words across all top word lists,
  which exposes models that learned the same topic several times.
* ``topic_recovery``: for synthetic data, optimal matching to the truth.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Callable, Sequence

import numpy as np

from .corpus import Corpus
from .mathutil import match_topics


def top_word_ids(topic_word: np.ndarray, n: int = 10) -> list[np.ndarray]:
    return [np.argsort(-row, kind="stable")[:n] for row in topic_word]


def _doc_sets(corpus: Corpus) -> list[set[int]]:
    return [set(map(int, d)) for d in corpus.docs]


def _co_doc_frequency(doc_sets: list[set[int]], words: Sequence[int]):
    words = [int(w) for w in words]
    single = {w: 0 for w in words}
    pair = {}
    for s in doc_sets:
        present = [w for w in words if w in s]
        for w in present:
            single[w] += 1
        for a, b in combinations(sorted(present), 2):
            pair[(a, b)] = pair.get((a, b), 0) + 1
    return single, pair


def umass_coherence(topic_word: np.ndarray, corpus: Corpus, n: int = 10) -> list[float]:
    """Per topic UMass coherence.

    For top words ranked w_1..w_n: sum_{i>j} log((D(w_i, w_j) + 1) / D(w_j)),
    where D counts documents. Higher (closer to zero) is better.
    """
    doc_sets = _doc_sets(corpus)
    scores = []
    for top in top_word_ids(topic_word, n):
        single, pair = _co_doc_frequency(doc_sets, top)
        s = 0.0
        for i in range(1, len(top)):
            for j in range(i):
                wi, wj = int(top[i]), int(top[j])
                dij = pair.get((min(wi, wj), max(wi, wj)), 0)
                if single[wj] == 0:
                    continue
                s += math.log((dij + 1) / single[wj])
        scores.append(s)
    return scores


def npmi_coherence(topic_word: np.ndarray, corpus: Corpus, n: int = 10, eps: float = 1e-12) -> list[float]:
    """Per topic mean normalised PMI over all top word pairs, in [-1, 1].

    NPMI(a, b) = log(p(a, b) / (p(a) p(b))) / -log p(a, b) with document level
    probabilities. Pairs that never co occur score -1 by convention.
    """
    doc_sets = _doc_sets(corpus)
    D = len(doc_sets)
    scores = []
    for top in top_word_ids(topic_word, n):
        single, pair = _co_doc_frequency(doc_sets, top)
        vals = []
        for a, b in combinations(sorted(int(w) for w in top), 2):
            pab = pair.get((a, b), 0) / D
            if pab == 0:
                vals.append(-1.0)
                continue
            pa, pb = single[a] / D, single[b] / D
            if pab >= 1.0 - eps:
                vals.append(1.0)
                continue
            vals.append(math.log(pab / (pa * pb)) / -math.log(pab))
        scores.append(float(np.mean(vals)) if vals else 0.0)
    return scores


def topic_diversity(topic_word: np.ndarray, n: int = 25) -> float:
    tops = top_word_ids(topic_word, n)
    return len(set(np.concatenate(tops).tolist())) / (n * len(tops))


def document_completion_perplexity(
    topic_word: np.ndarray,
    infer_theta: Callable[[np.ndarray], np.ndarray],
    corpus: Corpus,
    seed: int = 0,
) -> float:
    """Perplexity of the held out half of each document given the observed half.

    Token order inside a document is shuffled with ``seed`` before splitting
    so the result does not depend on where words happen to sit.
    """
    rng = np.random.default_rng(seed)
    log_lik = 0.0
    n_tokens = 0
    for doc in corpus.docs:
        if len(doc) < 2:
            continue
        perm = rng.permutation(doc)
        half = len(perm) // 2
        observed, held_out = perm[:half], perm[half:]
        theta = infer_theta(observed)
        probs = theta @ topic_word[:, held_out]
        log_lik += float(np.log(np.maximum(probs, 1e-300)).sum())
        n_tokens += len(held_out)
    return float(math.exp(-log_lik / n_tokens))


def topic_recovery(true_topics: np.ndarray, learned_topics: np.ndarray) -> dict:
    order, divs = match_topics(true_topics, learned_topics)
    return {"order": order, "js_divergence": divs, "mean_js": float(divs.mean()), "max_js": float(divs.max())}
