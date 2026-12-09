import itertools
import math

import numpy as np
import pytest

from ldalab.mathutil import digamma, dirichlet_expectation, gammaln, hungarian, js_divergence, match_topics


def test_digamma_known_values():
    euler = 0.5772156649015329
    assert digamma(1.0) == pytest.approx(-euler, abs=1e-12)
    assert digamma(0.5) == pytest.approx(-euler - 2 * math.log(2), abs=1e-12)
    # psi(n) = H_{n-1} - gamma
    assert digamma(10.0) == pytest.approx(sum(1 / k for k in range(1, 10)) - euler, abs=1e-12)


def test_digamma_matches_numerical_derivative_of_lgamma():
    xs = np.array([1e-3, 0.01, 0.3, 1.7, 5.9, 6.0, 12.5, 300.0])
    h = 1e-6
    numeric = np.array([(math.lgamma(x + h) - math.lgamma(x - h)) / (2 * h) for x in xs])
    assert np.allclose(digamma(xs), numeric, rtol=1e-6, atol=1e-4)


def test_digamma_recurrence_and_shape():
    x = np.random.default_rng(0).uniform(0.01, 20, size=(4, 5))
    assert digamma(x).shape == (4, 5)
    assert np.allclose(digamma(x + 1), digamma(x) + 1 / x, atol=1e-12)
    with pytest.raises(ValueError):
        digamma(np.array([1.0, 0.0]))


def test_gammaln_matches_math():
    xs = np.array([0.1, 1.0, 2.5, 100.0])
    assert np.allclose(gammaln(xs), [math.lgamma(x) for x in xs])
    assert isinstance(gammaln(3.0), float)


def test_dirichlet_expectation_against_monte_carlo():
    rng = np.random.default_rng(1)
    a = np.array([0.5, 2.0, 7.0])
    samples = rng.dirichlet(a, size=200_000)
    assert np.allclose(dirichlet_expectation(a), np.log(samples).mean(axis=0), atol=0.02)
    rows = dirichlet_expectation(np.vstack([a, a[::-1]]))
    assert np.allclose(rows[1], rows[0][::-1])


def test_js_divergence_properties():
    p = np.array([0.7, 0.2, 0.1])
    q = np.array([0.1, 0.1, 0.8])
    assert js_divergence(p, p) == pytest.approx(0.0, abs=1e-15)
    assert js_divergence(p, q) == pytest.approx(js_divergence(q, p))
    assert js_divergence([1, 0], [0, 1]) == pytest.approx(1.0)
    assert 0 < js_divergence(p, q) < 1


@pytest.mark.parametrize("seed", range(20))
def test_hungarian_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 7))
    cost = rng.integers(0, 20, size=(n, n)).astype(float)
    best = min(sum(cost[i, p[i]] for i in range(n)) for p in itertools.permutations(range(n)))
    assign = hungarian(cost)
    assert sorted(assign.tolist()) == list(range(n))
    assert cost[np.arange(n), assign].sum() == pytest.approx(best)


def test_match_topics_recovers_a_permutation():
    rng = np.random.default_rng(3)
    topics = rng.dirichlet(np.full(30, 0.1), size=6)
    perm = rng.permutation(6)
    order, divs = match_topics(topics, topics[perm])
    assert np.array_equal(perm[order], np.arange(6))
    assert np.allclose(divs, 0.0, atol=1e-12)
