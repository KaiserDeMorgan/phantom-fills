"""Exact fill probabilities for a tiny queue, from the Markov chain itself. No simulation.

Every order cancels at c * q ** g per second, where q counts the orders others can see. One order each; new orders
arrive at `limit`, trades of one lot at `market`. `ahead` and `behind` are the orders around ours when we join.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import expm_multiply


def fill_probability(ahead, behind, limit, market, c, g, seconds, seen=True, cap=14):
    rate = lambda q: c * q**g if q else 0.0
    states = ["filled"] + [(a, b) for a in range(ahead + 1) for b in range(cap + 1)]
    index = {s: i for i, s in enumerate(states)}
    to, frm, v = [], [], []
    for s in states[1:]:
        a, b = s
        each = rate(a + b + seen)
        for t, r in (((a, b + 1), limit * (b < cap)), ((a - 1, b) if a else "filled", market), ((a - 1, b), a * each), ((a, b - 1), b * each)):
            if r > 0:
                to += [index[t], index[s]]; frm += [index[s]] * 2; v += [r, -r]
    start = np.zeros(len(states))
    start[index[(ahead, behind)]] = 1
    return expm_multiply(coo_matrix((v, (to, frm)), shape=(len(states),) * 2).tocsr() * seconds, start)[0]
