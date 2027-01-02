"""Thinning rules, and the first-order formula, checked exactly by solving small markets as Markov chains. No simulation.

    python3 scripts/small_markets.py

one at a time   at most one order leaves per cancel on the tape, and a clock supplies what the tape cannot
together        each kept order leaves on its own draw, so several can leave at once; with the clock when the queue is empty
no clock        the same, but kept orders never leave an empty queue

The second part compares the first-order formula with the truth, and its error with the bound proved in the study.
"""
from itertools import product
from math import comb

import numpy as np
from scipy.linalg import expm
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import expm_multiply


def solve(states, flows, start, seconds):
    index = {s: i for i, s in enumerate(states)}
    to, frm, v = [], [], []
    for s in states:
        for t, r in flows(s):
            if r > 0:
                to += [index[t], index[s]]; frm += [index[s]] * 2; v += [r, -r]
    x = np.zeros(len(states))
    x[index[start]] = 1
    return expm_multiply(coo_matrix((v, (to, frm)), shape=(len(states),) * 2).tocsr() * seconds, x)[index["filled"]]


def truth(a0, b0, limit, market, c, g, seconds, cap, seen=1):
    def flows(s):
        if s == "filled":
            return []
        a, b = s
        each = c * (a + b + seen) ** g if a + b + seen else 0
        return [((a, min(b + 1, cap)), limit * (b < cap)), ((a - 1, b) if a else "filled", market), ((a - 1, b), a * each), ((a, b - 1), b * each)]
    return solve(["filled"] + [(a, b) for a in range(a0 + 1) for b in range(cap + 1)], flows, (a0, b0), seconds)


def thinned(a0, b0, limit, market, c, g, seconds, cap, rule):
    """State: a, b orders on the tape ahead and behind; x, y orders kept ahead and behind."""
    rate = lambda q: c * q**g if q else 0

    def flows(s):
        if s == "filled":
            return []
        a, b, x, y = s
        n, out = a + b, []
        if b < cap:
            out.append(((a, b + 1, x, y), limit))
        if a:
            out.append(((a - 1, b, x, y), market))
        else:
            out.append(((0, b - (b > 0), x - 1, min(y + (b > 0), cap)) if x else "filled", market))
        if n:
            p, each = ((n + x + y + 1) / n) ** g, rate(n)
            for ahead, m in ((True, a), (False, b)):
                if not m:
                    continue
                left = (a - ahead, b - (not ahead))
                keep = lambda x, y: (*left, x + ahead, min(y + (not ahead), cap))
                if rule == "one at a time":
                    q = min(p / n, (1 - p) / (x + y)) if x + y else 0
                    out += [((*left, x, y), m * each * p), (keep(x, y), m * each * (1 - p - (x + y) * q))]
                    if x:
                        out.append((keep(x - 1, y), m * each * x * q))
                    if y:
                        out.append((keep(x, y - 1), m * each * y * q))
                else:
                    for i, j in product(range(x + 1), range(y + 1)):
                        w = comb(x, i) * comb(y, j) * (p / n) ** (i + j) * (1 - p / n) ** (x + y - i - j)
                        out += [((*left, x - i, y - j), m * each * w * p), (keep(x - i, y - j), m * each * w * (1 - p))]
            short = each * max(0, p - n * (1 - p) / (x + y)) if rule == "one at a time" and x + y else 0
        else:
            short = 0 if rule == "no clock" else rate(x + y + 1)
        if x:
            out.append(((a, b, x - 1, y), x * short))
        if y:
            out.append(((a, b, x, y - 1), y * short))
        return out

    states = ["filled"] + [(a, b, x, y) for a in range(a0 + 1) for b in range(cap + 1) for x in range(a0 + 1 - a) for y in range(cap + 1)]
    return solve(states, flows, (a0, b0, 0, 0), seconds)


def partly_seen(a0, b0, limit, market, c, base, g, seconds, share, cap=10):
    """Fill probability when others react with exponent share * g, and the average of log(1 + v/Q)^2 over cancels up to the front."""
    index = {(a, b): i for i, (a, b) in enumerate(product(range(a0 + 1), range(cap + 1)))}
    filled, total = len(index), len(index) + 1
    m = np.zeros((total + 1, total + 1))

    def go(i, j, r):
        m[j, i] += r
        m[i, i] -= r

    for (a, b), i in index.items():
        n = a + b
        each = c * n**base * ((1 + 1 / n) ** (share * g) if a else 1) if n else 0
        if a:
            m[total, i] += n * each * np.log1p(1 / n) ** 2
            go(i, index[a - 1, b], a * each)
        if b:
            go(i, index[a, b - 1], b * each)
        if b < cap:
            go(i, index[a, b + 1], limit)
        go(i, index[a - 1, b] if a else filled, market)
    x = np.zeros(total + 1)
    x[index[a0, b0]] = 1
    y = expm(m * seconds) @ x
    return y[filled], y[total]


if __name__ == "__main__":
    worst, n = {"one at a time": 0.0, "together": 0.0, "no clock": 0.0}, 0
    for a, b, limit, market, c, g, seconds in product((2, 3), (0, 2), (0.0, 1.0), (0.5, 1.0, 3.0), (1.0, 3.0), (-0.3, -0.7, -1.5), (1.0, 2.0, 4.0)):
        case = a, b, limit, market, c, g, seconds, 0 if limit == b == 0 else 8
        right, n = truth(*case), n + 1
        for rule in worst:
            worst[rule] = max(worst[rule], abs(thinned(*case, rule) - right))
    print(f"largest error in the fill probability over {n} small markets, in percentage points")
    for rule, e in worst.items():
        print(f"  {rule:<14}{100 * e:8.4f}")

    ratio, n, d = [], 0, 1e-4
    for a, b, limit, market, c, g, seconds in product((1, 2, 3), (0, 2), (0.0, 2.0), (0.5, 1.5), (1.0, 3.0), (-1.5, -0.7, -0.3, 0.7), (0.5, 2.0)):
        case = a, b, limit, market, c, -0.2, g, seconds
        p = lambda share: partly_seen(*case, share)[0]
        error = abs(p(1) - p(0) - (p(d) - p(-d)) / (2 * d))
        ratio.append(error / (0.5 * g * g * max(partly_seen(*case, s)[1] for s in np.linspace(0, 1, 6))))
    print(f"first-order formula, {len(ratio)} small markets: its error is at most {max(ratio):.0%} of the proved bound")
