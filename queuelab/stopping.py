"""Project 2: when should a resting order leave the queue?

States are (lots ahead, signal). From a state the order can move up, fill, be run over (the price
falls through it, so it fills at a loss), be left behind (worth `outside`), or see the signal change.
Cancelling is final but takes `delay` seconds, during which all of that can still happen.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm


@dataclass
class Model:
    ahead: int                # largest number of lots ahead
    advance: np.ndarray       # [ahead, signal] rate of moving up one place, ahead >= 1
    fill: np.ndarray          # [signal] rate of trades reaching us at the front
    run_over: np.ndarray      # [signal] rate at which the price falls through us
    left_behind: np.ndarray   # [signal] rate at which the price moves away
    switch: np.ndarray        # [signal, signal] generator of the signal
    fill_value: np.ndarray    # [signal] value of a normal fill
    run_over_value: float     # value of being run over, negative
    outside: float = 0.0      # value of having no order

    def generator(self):
        """Q over live states, and the value flowing in per second from exits."""
        nz = len(self.fill)
        n = (self.ahead + 1) * nz
        q, r = np.zeros((n, n)), np.zeros(n)
        for a in range(self.ahead + 1):
            for z in range(nz):
                i = a * nz + z
                for z2 in range(nz):
                    if z2 != z:
                        q[i, a * nz + z2] += self.switch[z, z2]
                if a > 0:
                    q[i, (a - 1) * nz + z] += self.advance[a, z]
                    exits = 0.0
                else:
                    r[i] += self.fill[z] * self.fill_value[z]
                    exits = self.fill[z]
                r[i] += self.run_over[z] * self.run_over_value + self.left_behind[z] * self.outside
                q[i, i] = -(q[i].sum() - q[i, i] + exits + self.run_over[z] + self.left_behind[z])
        return q, r


def cancel_value(m, delay):
    """Value of sending a cancel now: ride the uncontrolled queue for `delay`, then take `outside`."""
    q, r = m.generator()
    n = len(r)
    big = np.zeros((n + 1, n + 1))
    big[:n, :n], big[:n, n] = q * delay, r * delay
    e = expm(big)
    return e[:n, :n].sum(1) * m.outside + e[:n, n]


def policy_value(m, delay, cancel):
    """Value of cancelling exactly in the states flagged by `cancel`."""
    q, r = m.generator()
    c = cancel_value(m, delay)
    a, b = np.where(cancel[:, None], np.eye(len(r)), -q), np.where(cancel, c, r)
    return np.linalg.solve(a, b)


def solve(m, delay):
    """Policy iteration for optimal stopping. Ends in finitely many steps at the optimum."""
    q, r = m.generator()
    c, rate = cancel_value(m, delay), -np.diag(q)
    cancel = np.zeros(len(r), bool)
    while True:
        v = policy_value(m, delay, cancel)
        wait = (r + q @ v + rate * v) / rate
        new = c > wait + 1e-12
        if (new == cancel).all():
            return v, cancel
        cancel = new


def signal_mix(m):
    """Long-run share of time in each signal state."""
    k = len(m.fill)
    a = np.vstack([m.switch.T, np.ones(k)])
    return np.linalg.lstsq(a, np.r_[np.zeros(k), 1.0], rcond=None)[0]


def best_blind(m, delay):
    """Best rule that sees the queue but not the signal, by trying every set of places to cancel in."""
    nz, mix, best = len(m.fill), signal_mix(m), (-np.inf, None)
    for bits in range(2 ** (m.ahead + 1)):
        rule = np.repeat([(bits >> a) & 1 == 1 for a in range(m.ahead + 1)], nz)
        v = policy_value(m, delay, rule)[-nz:] @ mix
        if v > best[0]:
            best = (v, rule)
    return best
