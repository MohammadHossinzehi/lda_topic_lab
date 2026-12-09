"""Turning raw text into the integer bag of words representation every model uses.

A ``Corpus`` stores each document as a NumPy array of word ids (token order is
kept, which the Gibbs sampler needs) plus the ``Vocabulary`` that maps ids back
to strings. Variational inference wants (ids, counts) pairs instead, which
``Corpus.bow`` produces on demand.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

_TOKEN = re.compile(r"[a-z][a-z']+")

# A compact English stop list: enough to keep function words out of topics
# without pulling in NLTK.
STOPWORDS = frozenset(
    """
    a about above after again against all also am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further had
    has have having he her here hers herself him himself his how i if in into is it its itself just
    me more most my myself no nor not now of off on once only or other our ours ourselves out over
    own same she should so some such than that the their theirs them themselves then there these
    they this those through to too under until up very was we were what when where which while who
    whom why will with would you your yours yourself yourselves one two also may might must shall
    us said like get got make made many much new well even back way use used using its it's
    """.split()
)


def tokenize(text: str, stopwords: Iterable[str] = STOPWORDS, min_len: int = 3) -> list[str]:
    """Lower case, keep alphabetic tokens, drop stop words and very short tokens."""
    stop = stopwords if isinstance(stopwords, (set, frozenset)) else set(stopwords)
    out = []
    for tok in _TOKEN.findall(text.lower()):
        tok = tok.strip("'")
        if len(tok) >= min_len and tok not in stop:
            out.append(tok)
    return out


@dataclass
class Vocabulary:
    words: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.index = {w: i for i, w in enumerate(self.words)}

    def __len__(self) -> int:
        return len(self.words)

    def __getitem__(self, i: int) -> str:
        return self.words[i]

    def id(self, word: str) -> int | None:
        return self.index.get(word)


@dataclass
class Corpus:
    docs: list[np.ndarray]
    vocab: Vocabulary

    @property
    def num_docs(self) -> int:
        return len(self.docs)

    @property
    def num_tokens(self) -> int:
        return int(sum(len(d) for d in self.docs))

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def bow(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """(unique ids, counts) per document, the sparse form VB inference uses."""
        out = []
        for d in self.docs:
            ids, cts = np.unique(d, return_counts=True)
            out.append((ids.astype(np.int64), cts.astype(np.float64)))
        return out

    def doc_frequencies(self) -> np.ndarray:
        df = np.zeros(self.vocab_size, dtype=np.int64)
        for d in self.docs:
            df[np.unique(d)] += 1
        return df

    def split(self, test_fraction: float = 0.2, seed: int = 0) -> tuple["Corpus", "Corpus"]:
        """Random document level train/test split sharing one vocabulary."""
        rng = np.random.default_rng(seed)
        perm = rng.permutation(self.num_docs)
        n_test = int(round(test_fraction * self.num_docs))
        test_idx, train_idx = perm[:n_test], perm[n_test:]
        return (
            Corpus([self.docs[i] for i in train_idx], self.vocab),
            Corpus([self.docs[i] for i in test_idx], self.vocab),
        )

    @classmethod
    def from_token_lists(
        cls,
        token_lists: Sequence[Sequence[str]],
        min_df: int = 1,
        max_df_ratio: float = 1.0,
        max_vocab: int | None = None,
    ) -> "Corpus":
        """Build a corpus, pruning words that are too rare or too common.

        ``min_df`` is an absolute document count, ``max_df_ratio`` a fraction
        of documents. With ``max_vocab`` only the most frequent survivors stay.
        Words are ordered by descending corpus frequency then alphabetically,
        which keeps ids deterministic. Documents that end up empty are dropped.
        """
        n_docs = len(token_lists)
        df: Counter[str] = Counter()
        tf: Counter[str] = Counter()
        for toks in token_lists:
            tf.update(toks)
            df.update(set(toks))
        keep = [w for w in tf if df[w] >= min_df and df[w] <= max_df_ratio * n_docs]
        keep.sort(key=lambda w: (-tf[w], w))
        if max_vocab is not None:
            keep = keep[:max_vocab]
        vocab = Vocabulary(keep)
        docs = []
        for toks in token_lists:
            ids = [vocab.index[t] for t in toks if t in vocab.index]
            if ids:
                docs.append(np.array(ids, dtype=np.int64))
        return cls(docs, vocab)

    @classmethod
    def from_texts(cls, texts: Sequence[str], **kwargs) -> "Corpus":
        return cls.from_token_lists([tokenize(t) for t in texts], **kwargs)
