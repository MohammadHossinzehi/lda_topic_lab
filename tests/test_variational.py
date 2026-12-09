import itertools

import numpy as np
import pytest

from ldalab import VariationalLDA, block_topics, sample_corpus, topic_recovery
from ldalab.corpus import Corpus, Vocabulary
from ldalab.gibbs import log_p_words_given_z, log_p_z


@pytest.fixture(scope="module")
def planted():
    truth = block_topics(4, 10, noise=0.05)
    return truth, sample_corpus(truth, num_docs=150, doc_length=(30, 60), alpha=0.2, seed=3)


def test_batch_elbo_never_decreases(planted):
    _, data = planted
    m = VariationalLDA(4, alpha=0.1, eta=0.01, e_step_tol=1e-8, seed=0).fit_batch(data.corpus, iterations=40, tol=0)
    elbo = np.array(m.history.elbo)
    assert len(elbo) == 40
    assert np.all(np.diff(elbo) >= -1e-6 * np.abs(elbo[1:]))


def test_batch_with_restarts_recovers_topics(planted):
    truth, data = planted
    m = VariationalLDA(4, seed=0).fit_batch(data.corpus, restarts=4)
    assert topic_recovery(truth, m.topic_word)["mean_js"] < 0.06


def test_online_recovers_topics(planted):
    truth, data = planted
    m = VariationalLDA(4, seed=0).fit_online(data.corpus, batch_size=25, passes=10, restarts=3)
    assert topic_recovery(truth, m.topic_word)["mean_js"] < 0.06


def test_online_step_sizes_follow_robbins_monro_schedule(planted):
    _, data = planted
    m = VariationalLDA(4, tau0=10.0, kappa=0.6, seed=0)
    m.fit_online(data.corpus, batch_size=30, passes=2, log_every=1)
    expected = [(10.0 + t) ** -0.6 for t in range(m.updates)]
    assert np.allclose(m.history.rho, expected)
    assert all(a > b for a, b in zip(m.history.rho, m.history.rho[1:]))


def test_kappa_outside_convergent_range_is_rejected():
    with pytest.raises(ValueError):
        VariationalLDA(3, kappa=0.5)
    with pytest.raises(ValueError):
        VariationalLDA(3, init="kmeans")


def test_sufficient_statistics_conserve_token_mass(planted):
    _, data = planted
    m = VariationalLDA(4, seed=0)
    m._init_lambda(data.corpus.vocab_size, data.corpus.bow())
    gamma, sstats = m.e_step(data.corpus.bow())
    assert sstats.sum() == pytest.approx(data.corpus.num_tokens, rel=1e-9)
    # gamma_d - alpha holds each document's expected topic counts
    assert np.allclose((gamma - m.alpha).sum(axis=1), [len(d) for d in data.corpus.docs], rtol=1e-6)


def test_transform_returns_distributions(planted):
    _, data = planted
    m = VariationalLDA(4, seed=0).fit_batch(data.corpus, iterations=10)
    theta = m.transform(data.corpus)
    assert theta.shape == (data.corpus.num_docs, 4)
    assert np.allclose(theta.sum(axis=1), 1.0)
    assert m.perplexity_bound(data.corpus) > 1.0


def test_elbo_is_a_lower_bound_on_the_exact_evidence():
    """For a tiny corpus log p(w) is a finite sum over every topic assignment,
    using the same collapsed formulas the Gibbs sampler relies on."""
    corpus = Corpus([np.array([0, 0, 1]), np.array([1, 2, 2]), np.array([0, 2])], Vocabulary(["a", "b", "c"]))
    K, alpha, eta = 2, 0.5, 0.4
    docs = corpus.docs
    flat_words = np.concatenate(docs)
    bounds = np.cumsum([0] + [len(d) for d in docs])
    log_terms = []
    for z in itertools.product(range(K), repeat=len(flat_words)):
        z = np.array(z)
        nwk = np.zeros((3, K), dtype=np.int64)
        np.add.at(nwk, (flat_words, z), 1)
        ndk = np.array([np.bincount(z[bounds[d] : bounds[d + 1]], minlength=K) for d in range(len(docs))])
        log_terms.append(
            log_p_words_given_z(nwk, nwk.sum(axis=0), eta)
            + log_p_z(ndk, ndk.sum(axis=1), np.full(K, alpha))
        )
    log_terms = np.array(log_terms)
    log_evidence = log_terms.max() + np.log(np.exp(log_terms - log_terms.max()).sum())

    m = VariationalLDA(K, alpha=alpha, eta=eta, e_step_tol=1e-10, seed=0)
    m.fit_batch(corpus, iterations=300, tol=0)
    elbo = m.history.elbo[-1]
    assert elbo <= log_evidence + 1e-9
    assert elbo > log_evidence - 3.0  # a tight bound, not just any negative number
