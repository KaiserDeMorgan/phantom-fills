"""How does cancelling change when an order joins the queue? Compare just before and just after real arrivals.

A slope across queue sizes cannot answer that: queues are long in calm markets, and calm markets also have
few cancels. Here every arrival is its own control, so anything that changes slowly drops out. News that brings
arrivals and changes cancelling at the same moment does not, and no test here can rule that out completely.
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import t as student

from . import SEC

FAR = np.iinfo(np.int64).max // 2
GONE = (ord("c"), ord("r"))  # a replaced order gives up its place, so to this queue it is a cancel


class _Queue:
    """Orders at one price that have rested for at least `season` ns, so a new arrival is never a reactor."""

    def __init__(self, t0, t1, fate, season):
        gone = np.where(fate == 0, FAR, t1)
        old = gone - t0 > season
        start, stop = t0[old] + season, gone[old]
        self.cancels = np.sort(stop[np.isin(fate[old], GONE)])
        times = np.concatenate([start, stop])
        order = np.argsort(times, kind="stable")
        self.t = times[order]
        self.n = np.cumsum(np.r_[np.ones(len(start)), -np.ones(len(stop))][order])
        self.area = np.r_[0.0, np.cumsum(self.n[:-1] * np.diff(self.t))] / SEC

    def _at(self, t):
        return np.maximum(np.searchsorted(self.t, t, side="right") - 1, 0)

    def orders(self, t):
        return np.where(t >= self.t[0], self.n[self._at(t)], 0)

    def exposure(self, t):
        """Order-seconds up to t."""
        k = self._at(t)
        return self.area[k] + np.where(t > self.t[k], self.n[k] * (t - self.t[k]) / SEC, 0.0)

    def count(self, t):
        return np.searchsorted(self.cancels, t, side="right")


def _state(q, opp, t, span):
    """What was visible when the first window opened: orders waiting, recent cancels per order, and imbalance."""
    n = np.maximum(q.orders(t), 1)
    return np.stack([n, (q.count(t) - q.count(t - span)) / n, n / np.maximum(opp, 1)], axis=1)


def windows(rep, edges, side=True, min_orders=5, sizes=(0, np.inf), quiet=0.0, at=None, rested=True):
    """Cancels and order-seconds in windows (seconds, relative to each arrival) at an unchanged best price.

    The risk set is open: an order counts from the moment it has rested `season` until it leaves, so one that
    cancels before the arrival is a cancel in the earlier window. Following only the orders present at the arrival
    would leave the earlier window with no cancels at all.

    `min_orders` must be resting when the first window opens; without it, short queues that happened to empty are
    dropped and the survivors look too calm. `sizes` keeps arrivals of that many shares. `quiet` keeps arrivals
    with no other arrival in the seconds before, so a burst counts once. `at` replaces the arrivals with other
    times, for controls. With `rested=False` every order counts from its arrival and only the newcomer itself is
    left out, which suits long windows: few orders rest that long, and requiring it would pick unusual queues.
    """
    lives, tob, trims = rep["lives"], rep["tob"], rep["trims"]
    e = np.array([int(round(x * SEC)) for x in edges])
    season = max(int(e[-1]), 1) if rested else 0
    best, size, opp = (tob["bid"], tob["bsz"], tob["asz"]) if side else (tob["ask"], tob["asz"], tob["bsz"])
    change = np.r_[True, np.diff(best) != 0]
    since = tob["t"][np.maximum.accumulate(np.where(change, np.arange(len(best)), 0))]
    starts = np.r_[tob["t"][change], FAR]
    trimmed = trims["t"] - lives["t0"][trims["life"]] > season
    out, dropped = [], 0
    for px in np.unique(best):
        k = (lives["buy"] == side) & (lives["px"] == px)
        if k.sum() < 100:
            continue
        t0, t1, fate, shares = (lives[c][k] for c in ("t0", "t1", "fate", "shares"))
        q = _Queue(t0, t1, fate, season)
        q.cancels = np.sort(np.r_[q.cancels, trims["t"][trimmed & k[trims["life"]]]])
        calm = np.diff(t0, prepend=-FAR) > quiet * SEC
        if at is not None:
            t0, shares, calm = np.asarray(at), np.zeros(len(at)), np.ones(len(at), bool)
        i = np.searchsorted(tob["t"], t0, side="left") - 1  # the quote just before the arrival
        ok = (i >= 0) & (best[i] == px) & (since[i] <= t0 + e[0]) & (q.orders(t0 + e[0]) >= min_orders)
        ok &= calm & (shares >= sizes[0]) & (shares <= sizes[1])
        stays = starts[np.minimum(np.searchsorted(starts, t0, side="right"), len(starts) - 1)] > t0 + e[-1]
        dropped += int((ok & ~stays).sum())
        ok &= stays
        t, j = t0[ok], i[ok]
        edge = t[:, None] + e[None, :]
        c, x = np.diff(q.count(edge), axis=1), np.diff(q.exposure(edge), axis=1)
        if not rested:  # take the newcomer's own cancel and waiting time back out
            end = np.where(fate[ok] == 0, FAR, t1[ok])[:, None]
            x -= np.clip(np.minimum(edge[:, 1:], end) - np.maximum(edge[:, :-1], t[:, None]), 0, None) / SEC
            c = c - ((edge[:, :-1] < end) & (end <= edge[:, 1:]) & np.isin(fate[ok], GONE)[:, None])
        out.append((t, shares[ok], np.log1p(shares[ok] / size[j]), 1 / (q.orders(t) + 1),
                    c, x, _state(q, opp[j], t + e[0], e[-1] - e[0])))
    names = ("t", "shares", "step", "crowd", "cancels", "exposure", "state")
    return dict(zip(names, (np.concatenate(v) for v in zip(*out)))) | {"dropped": dropped / max(dropped + sum(len(o[0]) for o in out), 1)}


def spread(boot, units):
    """Standard error from a bootstrap over `units` days or blocks, with the usual small-sample correction."""
    return np.nanstd(boot, axis=0, ddof=1) * np.sqrt(units / max(units - 1, 1))


def interval(best, se, units, level=95):
    """Student's t interval. Percentiles of the bootstrap are too narrow when there are few days: see scripts/coverage.py."""
    half = student.ppf(0.5 + level / 200, max(units - 1, 1)) * se
    return best - half, best + half


def _root(f):
    lo, hi = f(-60.0), f(60.0)
    return brentq(f, -60, 60) if np.isfinite(lo) and np.isfinite(hi) and lo * hi < 0 else np.nan


def _solve(step, after, before, eb, ea):
    """Exponent g with  sum(after * exp(-g * step)) / exposure_after = before / exposure_before."""
    return _root(lambda g: after @ np.exp(-g * step) - before / eb * ea)


def _solve_dose(step, after, before, eb, ea, zafter, zbefore, zeb, zea):
    """The same with a free constant: only the part of the change that grows with the size of the arrival."""
    def f(g):
        w = np.exp(-g * step)
        return np.log(zafter @ w / zea) - np.log(zbefore / zeb) - np.log(after @ w / ea) + np.log(before / eb)
    return _root(f)


def _days(reps):
    return reps if isinstance(reps, (list, tuple)) else [reps]


def reaction(reps, window, skip=0.0, side=True, min_orders=5, sizes=(0, np.inf), quiet=0.0, place_slope=0.0,
             block_seconds=600, draws=500, seed=0):
    """How cancelling changes when an order arrives, as an exponent, with a placebo that should be zero.

    This is an association. It is a response to the arrival only if nothing else changes cancelling at that moment.

    `reps` is one replay or a list of days. `window` is seconds on each side; `skip` ignores the first moments
    after the arrival. Rows of the result:
      reaction  the whole change, credited to the longer queue
      dose      only the part that grows with the size of the arrival; needs arrivals of different sizes
      placebo   two windows that both end before the arrival, so nothing in it can be a response
    Intervals resample blocks of time; give `block_seconds=86400` once there are enough days.
    attrs["tipping"] is the change in the cancel rate, from any other cause, that would explain the whole estimate.

    An arrival does two things to the others: it lengthens the queue, and it leaves them relatively nearer the
    front. `place_slope` (from hazards.cancel_model) removes the second, so that the exponent is about length alone.
    """
    edges = [-2 * window, -window, 0, skip, skip + window] if skip else [-2 * window, -window, 0, window]
    days = [windows(r, edges, side, min_orders, sizes, quiet) for r in _days(reps)]
    step, crowd, c, x, z = (np.concatenate([d[k] for d in days]) for k in ("step", "crowd", "cancels", "exposure", "shares"))
    when = np.concatenate([d["t"] + i * 86_400 * SEC for i, d in enumerate(days)])
    _, b = np.unique(when // int(block_seconds * SEC), return_inverse=True)
    level, k = np.unique(np.round(step, 4), return_inverse=True)
    blocks, a, z = b.max() + 1, c.shape[1] - 1, np.log(z / 50)
    pick = np.random.default_rng(seed).integers(0, blocks, (draws, blocks))
    hist = lambda w: np.bincount(b * len(level) + k, w, blocks * len(level)).reshape(blocks, -1)
    sums = lambda *cols: np.stack([np.bincount(b, v) for v in cols], axis=1)
    shift = np.exp(place_slope * _typical_place(place_slope) * crowd)
    main = hist(c[:, a] * shift), sums(c[:, 1], x[:, 1], x[:, a])
    row = {}

    def add(name, solve, tables):
        boot = [solve(level, *(v for h, t in tables for v in (h[p].sum(0), *t[p].sum(0)))) for p in pick]
        best, se = solve(level, *(v for h, t in tables for v in (h.sum(0), *t.sum(0)))), spread(boot, blocks)
        row[name] = [best, se, *interval(best, se, blocks)]

    add("reaction", _solve, [main])
    if np.ptp(z) > 0:
        add("dose", _solve_dose, [main, (hist(c[:, a] * shift * z), sums(c[:, 1] * z, x[:, 1] * z, x[:, a] * z))])
    add("placebo", _solve, [(hist(c[:, 1]), sums(c[:, 0], x[:, 0], x[:, 1]))])
    out = pd.DataFrame(row, index=["exponent", "se", "low", "high"]).T
    out.attrs.update(arrivals=len(b), dropped=float(np.mean([d["dropped"] for d in days])),
                     tipping=float(np.expm1(out.exponent["reaction"] * np.average(step, weights=c[:, a] + 1e-12))))
    return out


def _typical_place(slope):
    """Mean place of the canceller when the cancel rate goes as exp(slope * place)."""
    return 0.5 if abs(slope) < 1e-9 else 1 / -np.expm1(-slope) - 1 / slope


def day_sums(rep, window, skip=0.0, side=True, min_orders=5, sizes=(0, np.inf), quiet=0.0, place_slope=0.0):
    """One day's totals, enough to estimate the exponent again for any set of days. See correction.corrected."""
    w = windows(rep, [-window, 0, skip, skip + window] if skip else [-window, 0, window], side, min_orders, sizes, quiet)
    level, k = np.unique(np.round(w["step"], 4), return_inverse=True)
    c, x, z = w["cancels"], w["exposure"], np.log(w["shares"] / 50)
    after = c[:, -1] * np.exp(place_slope * _typical_place(place_slope) * w["crowd"])
    return dict(level=level, after=np.bincount(k, after), before=c[:, 0].sum(), eb=x[:, 0].sum(), ea=x[:, -1].sum(),
                zafter=np.bincount(k, after * z), zbefore=c[:, 0] @ z, zeb=x[:, 0] @ z, zea=x[:, -1] @ z)


def pooled(days, dose=False):
    """The exponent from several day_sums: the plain one, or only the part that grows with the arrival's size."""
    total, join = lambda k: sum(d[k] for d in days), lambda k: np.concatenate([d[k] for d in days])
    plain = join("level"), join("after"), total("before"), total("eb"), total("ea")
    return _solve_dose(*plain, join("zafter"), total("zbefore"), total("zeb"), total("zea")) if dose else _solve(*plain)


def fading(reps, lags, side=True, min_orders=5, draws=200, seed=0, block_seconds=600):
    """Does the change last? The exponent at increasing times after the arrival.

    Each window after the arrival is compared with its mirror image before it, so that anything symmetric in time
    drops out. By the later windows some arrivals have left and the queue has moved on, so the change in the cancel
    rate is divided by the change in queue length that is actually there (`longer`, in logs).
    A steady exponent means others respond to how long the queue is; one that falls means they get used to it.
    """
    rows = []
    for lo, hi in zip(lags[:-1], lags[1:]):
        parts = []
        for i, rep in enumerate(_days(reps)):
            w = windows(rep, [-hi, -lo, lo, hi] if lo else [-hi, 0, hi], side, min_orders, rested=False)
            at, size = rep["tob"]["t"], np.log(np.maximum(rep["tob"]["bsz" if side else "asz"], 1))
            look = lambda x: size[np.searchsorted(at, w["t"] + int(x * SEC), side="right") - 1]
            when = np.linspace(lo, hi, 5)[1:]
            longer = np.mean([look(x) - look(-x) for x in when], axis=0)
            both = np.ones(len(longer))  # any weight taken from the queue itself would favour one side
            parts.append(np.c_[w["t"] // int(block_seconds * SEC) + i * 10_000, w["cancels"][:, [0, -1]], w["exposure"][:, [0, -1]], longer * both, both])
        m = np.concatenate(parts)
        _, b = np.unique(m[:, 0], return_inverse=True)
        t = np.stack([np.bincount(b, v) for v in m[:, 1:].T], axis=1)
        value = lambda s: np.log((s[..., 1] / s[..., 3]) / (s[..., 0] / s[..., 2])) / (s[..., 4] / s[..., 5])
        boot = value(t[np.random.default_rng(seed).integers(0, len(t), (draws, len(t)))].sum(1))
        total = t.sum(0)
        rows.append([lo, hi, value(total), boot.std(), total[4] / total[5]])
    return pd.DataFrame(rows, columns=["start", "end", "exponent", "se", "longer"])


def shrink(exponent, late):
    """Exponents for Config.fade: `exponent` scaled by how much of the first window's change is left in each later one.

    Only shrinking is allowed. The later windows are noisy, and with mixed order sizes they drift away from zero.
    """
    left = np.clip(late["exponent"].to_numpy() / late["exponent"].iloc[0], 0, 1)
    return list(exponent * np.minimum.accumulate(left))


def controls(rep, window, skip=0.0, side=True, min_orders=5, every=0.05, cuts=4, seed=0):
    """The before-and-after change at arrivals, and at matched moments when nobody arrived.

    Control moments are random, with no arrival in the `skip` seconds on either side, and are weighted to have the
    same mix of queue length, recent cancelling and imbalance when the first window opens. Returns log changes in
    the cancel rate. A control change far from zero means the state alone predicts a change.
    """
    edges = [-window, 0, skip, skip + window] if skip else [-window, 0, window]
    hit = windows(rep, edges, side, min_orders)
    t = np.random.default_rng(seed).uniform(rep["tob"]["t"][0], rep["tob"]["t"][-1], int(np.ptp(rep["tob"]["t"]) / SEC / every))
    miss = windows(rep, edges, side, min_orders, at=np.sort(t).astype(np.int64))
    near = np.searchsorted(hit["t"], miss["t"])
    gap = np.minimum(miss["t"] - hit["t"][np.maximum(near - 1, 0)], hit["t"][np.minimum(near, len(hit["t"]) - 1)] - miss["t"])
    keep = np.abs(gap) > skip * SEC
    grid = [np.unique(np.quantile(v, np.linspace(0, 1, cuts + 1)[1:-1])) for v in hit["state"].T]
    cell = lambda s: sum(np.searchsorted(g, v, side="right") * (cuts + 1) ** i for i, (g, v) in enumerate(zip(grid, s.T)))
    a, b = cell(hit["state"]), cell(miss["state"][keep])
    share = np.bincount(a, minlength=(cuts + 1) ** 3) / np.maximum(np.bincount(b, minlength=(cuts + 1) ** 3), 1)
    change = lambda c, x, w: np.log((c[:, -1] @ w / (x[:, -1] @ w)) / (c[:, 0] @ w / (x[:, 0] @ w)))
    return pd.Series({"arrivals": change(hit["cancels"], hit["exposure"], np.ones(len(a))),
                      "controls": change(miss["cancels"][keep], miss["exposure"][keep], share[b]), "matched": float(keep.sum())})


def profile(rep, edges, side=True, min_orders=5):
    """Cancel rate per resting order around an arrival, relative to its level before. Look for the reaction time."""
    w = windows(rep, edges, side, min_orders)
    c, x, before = w["cancels"].sum(0), w["exposure"].sum(0), np.asarray(edges[1:]) <= 0
    rel = c / x / (c[before].sum() / x[before].sum())
    return pd.DataFrame({"start": edges[:-1], "end": edges[1:], "relative": rel, "se": rel / np.sqrt(np.maximum(c, 1))})
