"""Small numerical kernels LDA needs, written so the package depends on NumPy only.

* ``digamma``: vectorised psi(x) via upward recurrence plus the asymptotic series.
* ``gammaln``: vectorised log Gamma built on ``math.lgamma``.
* ``dirichlet_expectation``: E[log X] for X ~ Dirichlet(a), row wise.
* ``js_divergence``: Jensen Shannon divergence between discrete distributions.
* ``hungarian``: Kuhn Munkres minimum cost assignment for a square cost matrix,
  used to line learned topics up with ground truth topics.
"""

from __future__ import annotations

import math

import numpy as np

_LGAMMA = np.frompyfunc(math.lgamma, 1, 1)


def gammaln(x):
    """log |Gamma(x)| elementwise, returned as float64."""
    arr = np.asarray(x, dtype=np.float64)
    out = _LGAMMA(arr)
    if arr.ndim == 0:
        return float(out)
    return out.astype(np.float64)


def digamma(x):
    """psi(x) = d/dx log Gamma(x) for x > 0, accurate to about 1e-12.

    For small arguments the recurrence psi(x) = psi(x + 1) - 1/x pushes x up to
    at least 10, where the asymptotic expansion in 1/x^2 converges fast.
    """
    x = np.array(x, dtype=np.float64, copy=True)
    if np.any(x <= 0):
        raise ValueError("digamma is only implemented for positive arguments")
    result = np.zeros_like(x)
    small = x < 10.0
    while np.any(small):
        result[small] -= 1.0 / x[small]
        x[small] += 1.0
        small = x < 10.0
    inv = 1.0 / x
    inv2 = inv * inv
    series = inv2 * (1.0 / 12 - inv2 * (1.0 / 120 - inv2 * (1.0 / 252 - inv2 * (1.0 / 240 - inv2 * (1.0 / 132)))))
    result += np.log(x) - 0.5 * inv - series
    return result


def dirichlet_expectation(alpha):
    """E[log theta] under Dirichlet(alpha); works on a vector or on each row of a matrix."""
    alpha = np.asarray(alpha, dtype=np.float64)
    if alpha.ndim == 1:
        return digamma(alpha) - digamma(alpha.sum())
    return digamma(alpha) - digamma(alpha.sum(axis=1))[:, np.newaxis]


def js_divergence(p, q, base=2.0):
    """Jensen Shannon divergence; with base 2 it lies in [0, 1]."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))

    return (0.5 * kl(p, m) + 0.5 * kl(q, m)) / math.log(base)


def hungarian(cost):
    """Minimum cost perfect assignment on a square matrix (Kuhn Munkres, O(n^3)).

    Returns ``assignment`` where row ``i`` is matched to column ``assignment[i]``.
    This is the classic potentials formulation (e-maxx style) with 1 based
    sentinel row/column 0.
    """
    cost = np.asarray(cost, dtype=np.float64)
    n, m = cost.shape
    if n != m:
        raise ValueError("hungarian expects a square cost matrix")
    inf = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)  # p[j] = row matched to column j
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assignment = np.empty(n, dtype=np.int64)
    for j in range(1, n + 1):
        assignment[p[j] - 1] = j - 1
    return assignment


def match_topics(true_topics, learned_topics):
    """Align learned topics to true topics by minimum total JS divergence.

    Returns ``(order, divergences)`` where ``learned_topics[order[k]]`` is the
    learned topic matched to ``true_topics[k]`` and ``divergences[k]`` its JS
    divergence (base 2).
    """
    true_topics = np.asarray(true_topics)
    learned_topics = np.asarray(learned_topics)
    k = true_topics.shape[0]
    cost = np.array([[js_divergence(true_topics[i], learned_topics[j]) for j in range(k)] for i in range(k)])
    order = hungarian(cost)
    return order, cost[np.arange(k), order]
