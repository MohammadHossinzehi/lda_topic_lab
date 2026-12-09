"""Mean field variational Bayes for LDA, in batch and online (stochastic) form.

The factorised posterior is q(theta_d) = Dir(gamma_d), q(z_dn) = Cat(phi_dn)
and q(beta_k) = Dir(lambda_k). Following Hoffman, Blei and Bach (2010):

* E step, per document: alternate
      phi_dwk ∝ exp(E[log theta_dk] + E[log beta_kw])
      gamma_dk = alpha_k + sum_w n_dw phi_dwk
  until gamma stops moving. phi is never stored; its sufficient statistics are
  accumulated through a matrix product.
* M step: lambda = eta + sum_d n_dw phi_dwk (batch), or for a minibatch B out
  of D documents, blend lambda <- (1 - rho_t) lambda + rho_t (eta + D/|B| s)
  with step size rho_t = (tau0 + t)^(-kappa). kappa in (0.5, 1] satisfies the
  Robbins Monro conditions, so online VB converges to a stationary point of
  the same objective.

``elbo`` evaluates the evidence lower bound with phi re optimised in closed
form, which is what lets the batch algorithm be checked for monotone ascent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .corpus import Corpus
from .mathutil import dirichlet_expectation, gammaln

BOW = list  # list of (ids, counts)


@dataclass
class VBHistory:
    steps: list[int] = field(default_factory=list)
    elbo: list[float] = field(default_factory=list)
    rho: list[float] = field(default_factory=list)


class VariationalLDA:
    def __init__(
        self,
        num_topics: int,
        alpha: float = 0.1,
        eta: float = 0.01,
        tau0: float = 64.0,
        kappa: float = 0.7,
        e_step_tol: float = 1e-4,
        e_step_max_iter: int = 200,
        init: str = "seeded",
        seed: int | None = 0,
    ):
        if init not in ("seeded", "random"):
            raise ValueError("init must be 'seeded' or 'random'")
        self.init = init
        if not 0.5 < kappa <= 1.0:
            raise ValueError("kappa must lie in (0.5, 1] for the online updates to converge")
        self.K = num_topics
        self.alpha = np.full(num_topics, float(alpha))
        self.eta = float(eta)
        self.tau0 = tau0
        self.kappa = kappa
        self.tol = e_step_tol
        self.max_iter = e_step_max_iter
        self.rng = np.random.default_rng(seed)
        self.history = VBHistory()
        self.lam = None
        self.updates = 0

    # -------------------------------------------------------------- internals
    def _init_lambda(self, V: int, bow: BOW | None = None) -> None:
        """Initialise q(beta).

        ``random`` is Hoffman's gamma(100, 1/100) draw: nearly uniform topics.
        That is fine for online VB, whose noisy minibatch steps break the
        symmetry, but batch VB from there tends to settle into a merged topic
        local optimum. ``seeded`` (as in Blei's lda-c) gives each topic the
        word counts of a few random documents, which starts the topics apart.
        """
        self.V = V
        self.lam = self.rng.gamma(100.0, 1.0 / 100.0, size=(self.K, V))
        if self.init == "seeded" and bow:
            for k, d in enumerate(self._spread_seed_docs(bow, V)):
                ids, cts = bow[d]
                self.lam[k, ids] += cts
        self._refresh()

    def _spread_seed_docs(self, bow: BOW, V: int) -> list[int]:
        """Pick K seed documents k means++ style, using squared Hellinger distance.

        The first seed is uniform; each later one is drawn with probability
        proportional to its distance from the nearest seed so far. Seeding
        each topic from a document that looks unlike the others is what keeps
        batch VB out of the "two true topics merged into one" basin.
        """
        sqrt_p = np.zeros((len(bow), V))
        for d, (ids, cts) in enumerate(bow):
            sqrt_p[d, ids] = np.sqrt(cts / cts.sum())
        chosen = [int(self.rng.integers(len(bow)))]
        nearest = np.full(len(bow), np.inf)
        while len(chosen) < min(self.K, len(bow)):
            last = sqrt_p[chosen[-1]]
            dist = 1.0 - sqrt_p @ last  # squared Hellinger up to a factor
            nearest = np.minimum(nearest, np.maximum(dist, 0.0))
            weights = nearest ** 2
            weights[chosen] = 0.0
            if weights.sum() <= 0:
                weights = np.ones(len(bow))
                weights[chosen] = 0.0
            chosen.append(int(self.rng.choice(len(bow), p=weights / weights.sum())))
        while len(chosen) < self.K:  # fewer documents than topics
            chosen.append(int(self.rng.integers(len(bow))))
        return chosen

    def _refresh(self) -> None:
        self.Elogbeta = dirichlet_expectation(self.lam)
        self.expElogbeta = np.exp(self.Elogbeta)

    def e_step(self, bow: BOW, gamma_init: np.ndarray | None = None):
        """Return (gamma, sstats) for the given documents.

        ``sstats[k, w]`` is sum_d n_dw phi_dwk. Passing ``gamma_init`` warm
        starts every document, which batch mode uses to keep coordinate ascent
        strictly monotone across iterations.
        """
        D = len(bow)
        gamma = (
            self.rng.gamma(100.0, 1.0 / 100.0, size=(D, self.K)) if gamma_init is None else gamma_init.copy()
        )
        sstats = np.zeros((self.K, self.V))
        for d, (ids, cts) in enumerate(bow):
            gd = gamma[d]
            expElogbeta_d = self.expElogbeta[:, ids]
            for _ in range(self.max_iter):
                expElogtheta_d = np.exp(dirichlet_expectation(gd))
                phinorm = expElogtheta_d @ expElogbeta_d + 1e-100
                new_gd = self.alpha + expElogtheta_d * ((cts / phinorm) @ expElogbeta_d.T)
                change = np.mean(np.abs(new_gd - gd))
                gd = new_gd
                if change < self.tol:
                    break
            gamma[d] = gd
            expElogtheta_d = np.exp(dirichlet_expectation(gd))
            phinorm = expElogtheta_d @ expElogbeta_d + 1e-100
            sstats[:, ids] += np.outer(expElogtheta_d, cts / phinorm)
        sstats *= self.expElogbeta
        return gamma, sstats

    # ------------------------------------------------------------------ fit
    def fit_batch(
        self, corpus: Corpus, iterations: int = 100, tol: float = 1e-8, restarts: int = 1
    ) -> "VariationalLDA":
        """Classic batch VB: full E step over every document, then exact M step.

        Batch VB is deterministic coordinate ascent, so it stops in whichever
        local optimum its start leads to. ``restarts`` runs it from several
        seeded starts and keeps the one with the highest ELBO, which is a fair
        comparison because every run optimises the same objective.
        """
        bow = corpus.bow()
        best = None
        for _ in range(max(1, restarts)):
            if self.lam is None or best is not None or restarts > 1:
                self._init_lambda(corpus.vocab_size, bow)
            history = VBHistory()
            gamma = None
            prev = -np.inf
            for it in range(1, iterations + 1):
                gamma, sstats = self.e_step(bow, gamma)
                self.lam = self.eta + sstats
                self._refresh()
                bound = self.elbo(bow, gamma, total_docs=len(bow))
                history.steps.append(it)
                history.elbo.append(bound)
                history.rho.append(1.0)
                if abs(bound - prev) < tol * abs(bound):
                    break
                prev = bound
            if best is None or history.elbo[-1] > best[0]:
                best = (history.elbo[-1], self.lam.copy(), gamma, history)
        _, self.lam, self.gamma, self.history = best
        self._refresh()
        return self

    def partial_fit(self, minibatch: BOW, total_docs: int) -> float:
        """One online VB step on a minibatch; returns the step size used."""
        rho = (self.tau0 + self.updates) ** (-self.kappa)
        _, sstats = self.e_step(minibatch)
        target = self.eta + (total_docs / len(minibatch)) * sstats
        self.lam = (1.0 - rho) * self.lam + rho * target
        self._refresh()
        self.updates += 1
        return rho

    def fit_online(
        self, corpus: Corpus, batch_size: int = 32, passes: int = 5, log_every: int = 10, restarts: int = 1
    ) -> "VariationalLDA":
        """Stochastic VB over shuffled minibatches.

        With ``restarts`` > 1 the whole run is repeated from fresh seeded
        starts and the run with the highest full corpus ELBO is kept.
        """
        bow = corpus.bow()
        D = len(bow)
        best = None
        for r in range(max(1, restarts)):
            if self.lam is None or restarts > 1:
                self._init_lambda(corpus.vocab_size, bow)
                self.updates = 0
            history = VBHistory()
            for _ in range(passes):
                order = self.rng.permutation(D)
                for start in range(0, D, batch_size):
                    batch = [bow[i] for i in order[start : start + batch_size]]
                    rho = self.partial_fit(batch, D)
                    if log_every and self.updates % log_every == 0:
                        gamma, _ = self.e_step(batch)
                        history.steps.append(self.updates)
                        history.elbo.append(self.elbo(batch, gamma, total_docs=D))
                        history.rho.append(rho)
            if restarts > 1:
                gamma, _ = self.e_step(bow)
                score = self.elbo(bow, gamma)
            else:
                score = 0.0
            if best is None or score > best[0]:
                best = (score, self.lam.copy(), self.updates, history)
        _, self.lam, self.updates, self.history = best
        self._refresh()
        return self

    # -------------------------------------------------------------- objective
    def elbo(self, bow: BOW, gamma: np.ndarray, total_docs: int | None = None) -> float:
        """Evidence lower bound, with the per document terms scaled to ``total_docs``.

        phi is set to its optimum given gamma and lambda, so the word term
        reduces to sum_w n_dw log sum_k exp(E[log theta_dk] + E[log beta_kw]).
        """
        D = len(bow)
        total_docs = D if total_docs is None else total_docs
        Elogtheta = dirichlet_expectation(gamma)
        score = 0.0
        for d, (ids, cts) in enumerate(bow):
            x = Elogtheta[d][:, None] + self.Elogbeta[:, ids]
            m = x.max(axis=0)
            score += float(cts @ (m + np.log(np.exp(x - m).sum(axis=0))))
        # E[log p(theta | alpha)] - E[log q(theta | gamma)]
        score += float(np.sum((self.alpha - gamma) * Elogtheta))
        score += float(np.sum(gammaln(gamma) - gammaln(self.alpha)))
        score += float(np.sum(gammaln(self.alpha.sum()) - gammaln(gamma.sum(axis=1))))
        score *= total_docs / D
        # E[log p(beta | eta)] - E[log q(beta | lambda)]
        score += float(np.sum((self.eta - self.lam) * self.Elogbeta))
        score += float(np.sum(gammaln(self.lam) - gammaln(self.eta)))
        score += float(np.sum(gammaln(self.eta * self.V) - gammaln(self.lam.sum(axis=1))))
        return score

    # ------------------------------------------------------------- estimates
    @property
    def topic_word(self) -> np.ndarray:
        return self.lam / self.lam.sum(axis=1, keepdims=True)

    def transform(self, corpus_or_bow) -> np.ndarray:
        """Normalised E[theta] for each document."""
        bow = corpus_or_bow.bow() if isinstance(corpus_or_bow, Corpus) else corpus_or_bow
        gamma, _ = self.e_step(bow)
        return gamma / gamma.sum(axis=1, keepdims=True)

    def top_words(self, vocab, n: int = 10) -> list[list[str]]:
        return [[vocab[i] for i in np.argsort(-row)[:n]] for row in self.topic_word]

    def perplexity_bound(self, corpus: Corpus) -> float:
        """exp(-ELBO / N), an upper bound on held out perplexity (Hoffman et al.)."""
        bow = corpus.bow()
        gamma, _ = self.e_step(bow)
        # scale so the beta terms are not double counted against a different D
        bound = self.elbo(bow, gamma, total_docs=len(bow))
        n = sum(c.sum() for _, c in bow)
        return float(np.exp(-bound / n))
