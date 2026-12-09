import itertools

import numpy as np
import pytest

from ldalab import CollapsedGibbsLDA, block_topics, fold_in, minka_alpha_update, sample_corpus, topic_recovery
from ldalab.corpus import Corpus, Vocabulary
from ldalab.gibbs import log_p_z


@pytest.fixture(scope="module")
def planted():
    truth = block_topics(4, 10, noise=0.05)
    return truth, sample_corpus(truth, num_docs=120, doc_length=(30, 60), alpha=0.2, seed=7)


@pytest.fixture(scope="module")
def fitted(planted):
    _, data = planted
    return CollapsedGibbsLDA(4, alpha=0.1, beta=0.01, seed=0).fit(data.corpus, sweeps=80, log_every=10)


def test_count_tables_stay_consistent(fitted, planted):
    _, data = planted
    m = fitted
    assert m.ndk.sum() == m.nwk.sum() == m.nk.sum() == data.corpus.num_tokens
    assert np.array_equal(m.ndk.sum(axis=1), m.nd)
    assert np.array_equal(m.nwk.sum(axis=0), m.nk)
    # rebuild the tables from z and compare
    ndk = np.zeros_like(m.ndk)
    nwk = np.zeros_like(m.nwk)
    for d, (doc, z) in enumerate(zip(data.corpus.docs, m.z)):
        np.add.at(ndk[d], z, 1)
        np.add.at(nwk, (doc, z), 1)
    assert np.array_equal(ndk, m.ndk) and np.array_equal(nwk, m.nwk)
    assert (m.ndk >= 0).all() and (m.nwk >= 0).all()


def test_estimates_are_distributions(fitted):
    assert np.allclose(fitted.topic_word.sum(axis=1), 1.0)
    assert np.allclose(fitted.doc_topic.sum(axis=1), 1.0)


def test_log_joint_climbs_from_random_start(fitted):
    trace = fitted.history.log_joint
    assert trace[-1] > trace[0] + 1000


def test_recovers_planted_topics(fitted, planted):
    truth, _ = planted
    rec = topic_recovery(truth, fitted.topic_word)
    assert rec["mean_js"] < 0.05
    assert rec["max_js"] < 0.08


def test_seed_makes_runs_reproducible(planted):
    _, data = planted
    a = CollapsedGibbsLDA(4, seed=5).fit(data.corpus, sweeps=3, log_every=0)
    b = CollapsedGibbsLDA(4, seed=5).fit(data.corpus, sweeps=3, log_every=0)
    assert all(np.array_equal(x, y) for x, y in zip(a.z, b.z))


def test_chain_samples_the_exact_posterior():
    """On a corpus small enough to enumerate every z, the long run state
    frequencies must match p(z | w) computed by brute force."""
    corpus = Corpus([np.array([0, 0, 1]), np.array([1, 2])], Vocabulary(["a", "b", "c"]))
    K, alpha, beta = 2, 0.5, 0.3
    model = CollapsedGibbsLDA(K, alpha=alpha, beta=beta, seed=11)
    model._initialise(corpus)
    lengths = [len(d) for d in corpus.docs]
    n_tokens = sum(lengths)

    def state_log_joint(flat):
        model.z = [np.array(flat[:3]), np.array(flat[3:])]
        model.ndk[:] = 0
        model.nwk[:] = 0
        model.nk[:] = 0
        for d, (doc, z) in enumerate(zip(corpus.docs, model.z)):
            np.add.at(model.ndk[d], z, 1)
            np.add.at(model.nwk, (doc, z), 1)
            np.add.at(model.nk, z, 1)
        return model.log_joint()

    states = list(itertools.product(range(K), repeat=n_tokens))
    logp = np.array([state_log_joint(s) for s in states])
    exact = np.exp(logp - logp.max())
    exact /= exact.sum()

    state_log_joint(states[0])
    counts = {}
    for sweep in range(30000):
        model._sweep()
        if sweep >= 500:
            key = tuple(np.concatenate(model.z).tolist())
            counts[key] = counts.get(key, 0) + 1
    total = sum(counts.values())
    empirical = np.array([counts.get(s, 0) / total for s in states])
    assert 0.5 * np.abs(empirical - exact).sum() < 0.03


def test_minka_update_never_lowers_the_prior_likelihood():
    rng = np.random.default_rng(0)
    for _ in range(10):
        K = int(rng.integers(2, 8))
        ndk = rng.multinomial(40, rng.dirichlet(np.full(K, 0.3)), size=50)
        nd = ndk.sum(axis=1)
        alpha = rng.uniform(0.05, 3.0, size=K)
        before = log_p_z(ndk, nd, alpha)
        after = log_p_z(ndk, nd, minka_alpha_update(ndk, nd, alpha, iterations=1))
        assert after >= before - 1e-9


def test_minka_learns_an_asymmetric_prior():
    rng = np.random.default_rng(2)
    true_alpha = np.array([2.0, 0.5, 0.1])
    theta = rng.dirichlet(true_alpha, size=3000)
    ndk = np.array([rng.multinomial(200, t) for t in theta])
    alpha = minka_alpha_update(ndk, ndk.sum(axis=1), np.ones(3), iterations=200)
    assert np.allclose(alpha, true_alpha, rtol=0.15)


def test_alpha_optimisation_runs_inside_the_sampler(planted):
    _, data = planted
    m = CollapsedGibbsLDA(4, alpha=1.0, optimize_alpha_every=5, burn_in=10, seed=0)
    m.fit(data.corpus, sweeps=30, log_every=5)
    assert m.alpha.sum() < 4.0  # sparse planted documents pull alpha down from 1 per topic


def test_fold_in_estimates_theta_of_a_new_document(planted):
    truth, _ = planted
    rng = np.random.default_rng(0)
    theta = np.array([0.7, 0.3, 0.0, 0.0])
    z = rng.choice(4, size=400, p=theta)
    doc = np.array([rng.choice(truth.shape[1], p=truth[k]) for k in z])
    est = fold_in(truth, np.full(4, 0.1), doc, iterations=60, burn_in=20, seed=1)
    assert np.allclose(est, theta, atol=0.06)
    assert np.allclose(fold_in(truth, np.full(4, 0.1), np.array([], dtype=int)), 0.25)


def test_rejects_bad_alpha_shape():
    with pytest.raises(ValueError):
        CollapsedGibbsLDA(3, alpha=np.ones(2))


def test_log_joint_flags_a_chain_stuck_in_a_merged_topic_mode(fitted, planted):
    """Seed 1 on this corpus settles in a mode where two planted topics share
    one learned topic. Nothing about phi says so on real data, but the log
    joint does: it is far below the healthy chain, so running a few chains
    and keeping the best by log p(w, z) is a sound recipe."""
    truth, data = planted
    stuck = CollapsedGibbsLDA(4, alpha=0.1, beta=0.01, seed=1).fit(data.corpus, sweeps=80, log_every=10)
    assert topic_recovery(truth, stuck.topic_word)["mean_js"] > 0.1
    assert stuck.history.log_joint[-1] < fitted.history.log_joint[-1] - 500
