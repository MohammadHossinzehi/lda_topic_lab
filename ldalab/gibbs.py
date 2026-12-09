"""Collapsed Gibbs sampling for LDA (Griffiths and Steyvers, 2004).

theta and phi are integrated out analytically, so the chain only walks over
topic assignments z. Resampling one token's topic needs three count tables:

    p(z_i = k | z_-i, w) ∝ (n_dk + alpha_k) * (n_kw + beta) / (n_k + V beta)

where every count excludes token i itself. The asymmetric document topic prior
alpha can be learned with Minka's fixed point iteration, which Wallach, Mimno
and McCallum (2009) showed matters far more than tuning beta.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .corpus import Corpus
from .mathutil import digamma, gammaln


@dataclass
class GibbsHistory:
    sweeps: list[int] = field(default_factory=list)
    log_joint: list[float] = field(default_factory=list)
    alpha_sum: list[float] = field(default_factory=list)


class CollapsedGibbsLDA:
    """LDA fitted by collapsed Gibbs sampling.

    Parameters
    ----------
    num_topics: K.
    alpha: symmetric scalar or length K vector for the document topic prior.
    beta: symmetric topic word prior.
    optimize_alpha_every: if positive, run Minka's fixed point update on alpha
        every that many sweeps once ``burn_in`` sweeps have passed.
    seed: RNG seed; the sampler is fully deterministic given it.
    """

    def __init__(
        self,
        num_topics: int,
        alpha: float | np.ndarray = 0.1,
        beta: float = 0.01,
        optimize_alpha_every: int = 0,
        burn_in: int = 50,
        seed: int | None = 0,
    ):
        if num_topics < 1:
            raise ValueError("num_topics must be positive")
        self.K = num_topics
        self.alpha = (
            np.full(num_topics, float(alpha)) if np.isscalar(alpha) else np.asarray(alpha, dtype=np.float64).copy()
        )
        if self.alpha.shape != (num_topics,):
            raise ValueError("alpha must be a scalar or have one entry per topic")
        self.beta = float(beta)
        self.optimize_alpha_every = optimize_alpha_every
        self.burn_in = burn_in
        self.rng = np.random.default_rng(seed)
        self.history = GibbsHistory()

    # ------------------------------------------------------------------ setup
    def _initialise(self, corpus: Corpus) -> None:
        self.V = corpus.vocab_size
        self.docs = corpus.docs
        D, K, V = corpus.num_docs, self.K, self.V
        self.ndk = np.zeros((D, K), dtype=np.int64)
        self.nwk = np.zeros((V, K), dtype=np.int64)  # word major so nwk[w] is contiguous
        self.nk = np.zeros(K, dtype=np.int64)
        self.nd = np.array([len(d) for d in corpus.docs], dtype=np.int64)
        self.z = []
        for d, doc in enumerate(corpus.docs):
            zd = self.rng.integers(0, K, size=len(doc))
            self.z.append(zd)
            np.add.at(self.ndk[d], zd, 1)
            np.add.at(self.nwk, (doc, zd), 1)
            np.add.at(self.nk, zd, 1)
        self.sweeps_done = 0

    # ----------------------------------------------------------------- sampler
    def _sweep(self) -> None:
        alpha, beta, vbeta = self.alpha, self.beta, self.V * self.beta
        ndk, nwk, nk = self.ndk, self.nwk, self.nk
        rng = self.rng
        for d, doc in enumerate(self.docs):
            zd = self.z[d]
            ndk_d = ndk[d]
            us = rng.random(len(doc))
            for i in range(len(doc)):
                w = doc[i]
                k = zd[i]
                ndk_d[k] -= 1
                nwk[w, k] -= 1
                nk[k] -= 1
                p = (ndk_d + alpha) * (nwk[w] + beta) / (nk + vbeta)
                cdf = np.cumsum(p)
                k = int(np.searchsorted(cdf, us[i] * cdf[-1], side="right"))
                if k >= self.K:  # guards the measure zero u == 1 edge
                    k = self.K - 1
                zd[i] = k
                ndk_d[k] += 1
                nwk[w, k] += 1
                nk[k] += 1

    def fit(self, corpus: Corpus, sweeps: int = 200, log_every: int = 10, callback=None) -> "CollapsedGibbsLDA":
        self._initialise(corpus)
        return self.resume(sweeps, log_every, callback)

    def resume(self, sweeps: int, log_every: int = 10, callback=None) -> "CollapsedGibbsLDA":
        for _ in range(sweeps):
            self._sweep()
            self.sweeps_done += 1
            s = self.sweeps_done
            if self.optimize_alpha_every and s > self.burn_in and s % self.optimize_alpha_every == 0:
                self.alpha = minka_alpha_update(self.ndk, self.nd, self.alpha)
            if log_every and (s % log_every == 0 or s == 1):
                self.history.sweeps.append(s)
                self.history.log_joint.append(self.log_joint())
                self.history.alpha_sum.append(float(self.alpha.sum()))
                if callback:
                    callback(self)
        return self

    # --------------------------------------------------------------- estimates
    @property
    def topic_word(self) -> np.ndarray:
        """Posterior mean phi given the current state, K x V."""
        return ((self.nwk + self.beta) / (self.nk + self.V * self.beta)).T

    @property
    def doc_topic(self) -> np.ndarray:
        """Posterior mean theta given the current state, D x K."""
        return (self.ndk + self.alpha) / (self.nd[:, None] + self.alpha.sum())

    def log_joint(self) -> float:
        """log p(w, z | alpha, beta), the standard Gibbs convergence trace."""
        return log_p_words_given_z(self.nwk, self.nk, self.beta) + log_p_z(self.ndk, self.nd, self.alpha)

    def top_words(self, vocab, n: int = 10) -> list[list[str]]:
        phi = self.topic_word
        return [[vocab[i] for i in np.argsort(-row)[:n]] for row in phi]

    # ---------------------------------------------------------------- fold in
    def infer(self, doc: np.ndarray, iterations: int = 50, burn_in: int = 20, seed: int | None = None) -> np.ndarray:
        """Estimate theta for an unseen document with phi held fixed.

        Runs a small Gibbs chain over only this document's assignments and
        averages the theta estimate across post burn in samples.
        """
        return fold_in(self.topic_word, self.alpha, doc, iterations, burn_in, seed)


def fold_in(phi: np.ndarray, alpha: np.ndarray, doc: np.ndarray, iterations: int = 50, burn_in: int = 20, seed=None):
    rng = np.random.default_rng(seed)
    K = phi.shape[0]
    doc = np.asarray(doc, dtype=np.int64)
    if len(doc) == 0:
        return alpha / alpha.sum()
    phi_w = phi[:, doc].T  # N x K, the only columns this document touches
    z = rng.integers(0, K, size=len(doc))
    ndk = np.bincount(z, minlength=K).astype(np.float64)
    acc = np.zeros(K)
    kept = 0
    for it in range(iterations):
        us = rng.random(len(doc))
        for i in range(len(doc)):
            ndk[z[i]] -= 1
            p = (ndk + alpha) * phi_w[i]
            cdf = np.cumsum(p)
            k = min(int(np.searchsorted(cdf, us[i] * cdf[-1], side="right")), K - 1)
            z[i] = k
            ndk[k] += 1
        if it >= burn_in:
            acc += (ndk + alpha) / (len(doc) + alpha.sum())
            kept += 1
    return acc / max(kept, 1)


def log_p_words_given_z(nwk: np.ndarray, nk: np.ndarray, beta: float) -> float:
    V, K = nwk.shape
    return float(
        K * (gammaln(V * beta) - V * gammaln(beta)) + gammaln(nwk + beta).sum() - gammaln(nk + V * beta).sum()
    )


def log_p_z(ndk: np.ndarray, nd: np.ndarray, alpha: np.ndarray) -> float:
    D = ndk.shape[0]
    a0 = alpha.sum()
    return float(
        D * (gammaln(a0) - gammaln(alpha).sum()) + gammaln(ndk + alpha).sum() - gammaln(nd + a0).sum()
    )


def minka_alpha_update(ndk: np.ndarray, nd: np.ndarray, alpha: np.ndarray, iterations: int = 5) -> np.ndarray:
    """Minka's fixed point iteration for an asymmetric Dirichlet multinomial prior.

        alpha_k <- alpha_k * sum_d [psi(n_dk + alpha_k) - psi(alpha_k)]
                           / sum_d [psi(n_d + alpha_0) - psi(alpha_0)]

    Each step cannot decrease log p(z | alpha), which the test suite checks.
    """
    alpha = np.asarray(alpha, dtype=np.float64).copy()
    for _ in range(iterations):
        a0 = alpha.sum()
        num = (digamma(ndk + alpha) - digamma(alpha)).sum(axis=0)
        den = (digamma(nd + a0) - digamma(a0)).sum()
        alpha = np.maximum(alpha * num / den, 1e-6)
    return alpha
