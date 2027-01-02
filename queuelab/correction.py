"""How wrong replayed fills are, and two ways to correct them that rest on different assumptions."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

from . import Rates, SEC

SCORES = ["s_cancel_ahead", "s_cancel_behind", "s_market", "s_limit"]


def fit_rates(rep, edges, place_slope=0.0, memories=0):
    """Turn the engine's counts into smooth rates and the slope of each rate across queue sizes.

    Cancels are measured per resting order. That matters: the total cancel rate rises with the
    queue partly because there are more orders in it, and ours will not be one of the cancellers.
    `place_slope` is the place coefficient from hazards.cancel_model. `rep` is one replay or a list of days.
    `memories` is len(config.memory) used in the replay; the cancel rate then also depends on recent cancelling.

    The slopes describe how rates differ between long and short queues. They are only a *reaction* if nothing
    else moves queue size and cancelling together; identify.reaction measures the reaction itself.
    """
    c = sum(pd.DataFrame(r["counts"]) for r in (rep if isinstance(rep, (list, tuple)) else [rep]))
    cells = len(c) // (len(edges) - 1)
    size, cell = np.divmod(np.arange(len(c)), cells)
    mid = np.log(np.sqrt(np.asarray(edges[:-1]) * np.asarray(edges[1:])) / 100)
    flat = c.groupby(size).sum()
    use = (flat["time"] > 0) & (flat["cancel"] + flat["market"] + flat["limit"] >= 50)
    r, gamma, se = Rates(), {}, {}
    r.q_edges = list(map(float, edges))
    r.place_slope = place_slope

    def fit(d, name, exposure, extra=None):
        x = sm.add_constant(np.log(d["share_time"] / d["time"] / 100).rename("log_queue"))
        x = x if extra is None else x.join(extra)
        return sm.GLM(d[name], x, family=sm.families.Poisson(), offset=np.log(d[exposure])).fit()

    models = {k: fit(flat[use], k, "time") for k in ("market", "limit")}
    if cells == 1:
        models["cancel"] = fit(flat[use], "cancel", "order_time")
    else:
        cuts = round(cells ** (1 / memories))
        ok = c["order_time"].to_numpy() > 1.0
        digits = np.stack([cell // cuts**k % cuts for k in range(memories)], axis=1)
        dummies = {(k, j): (digits[:, k] == j).astype(float) for k in range(memories) for j in np.unique(digits[ok, k])[1:]}
        extra = pd.DataFrame(dummies, index=c.index)
        extra.columns = [f"m{k}_{j}" for k, j in dummies]
        models["cancel"] = m = fit(c[ok], "cancel", "order_time", extra[ok])
        table = np.stack([np.arange(cells) // cuts**k % cuts for k in range(memories)], axis=1)
        r.pace = list(np.exp(sum(m.params[f"m{k}_{j}"] * (table[:, k] == j) for k, j in dummies)))
    for name, m in models.items():
        gamma[name], se[name] = float(m.params["log_queue"]), float(m.bse["log_queue"])
        setattr(r, name, list(np.exp(m.params["const"] + gamma[name] * mid)))
    return r, gamma, se


def reaction(gamma, react=("cancel",)):
    """Exponents in the engine's channel order: cancel ahead, cancel behind, market, limit."""
    g = {k: (gamma[k] if k in react else 0.0) for k in ("cancel", "market", "limit")}
    return [g["cancel"], g["cancel"], g["market"], g["limit"]]


def pool(days):
    """Stack simulated orders from several days, keeping the days apart in time."""
    out = {k: np.concatenate([d[k] for d in days]) for k in days[0]}
    out["t0"] = np.concatenate([d["t0"] + i * 86_400 * SEC for i, d in enumerate(days)])
    return out


def estimates(sims, gamma, block_seconds, thinned=None, side=True, draws=1000, seed=0):
    """Fill probability from replay, corrected to first order in the exponent, by full reweighting, and by thinning.

    `thinned` holds the same orders replayed with config.thin on. Intervals resample whole blocks of time,
    since nearby simulated orders share a queue.
    """
    keep = sims["buy"] == side
    fill = (sims["end"][keep] == ord("f")).astype(float)
    score = sum(g * sims[k][keep] for g, k in zip(gamma, SCORES))
    weight = np.exp(sims["log_weight"][keep])
    cols = np.c_[fill, fill * (1 + score), fill * weight]
    names = ["replay", "first_order", "reweighted"]
    when, b = np.unique(sims["t0"][keep] // int(block_seconds * SEC), return_inverse=True)
    n = np.bincount(b)
    mean = np.stack([np.bincount(b, w) for w in cols.T], axis=1) / n[:, None]
    if thinned is not None:
        names.append("thinned")
        k = thinned["buy"] == side
        t = np.searchsorted(when, thinned["t0"][k] // int(block_seconds * SEC))
        mean = np.c_[mean, np.bincount(t, thinned["end"][k] == ord("f"), len(n)) / np.bincount(t, minlength=len(n))]
    pick = np.random.default_rng(seed).integers(0, len(n), (draws, len(n)))
    boot = (mean * n[:, None])[pick].sum(1) / n[pick].sum(1)[:, None]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame({"estimate": n @ mean / n.sum(), "low": lo, "high": hi}, index=names)


def diagnose(sims, block_seconds, side=True):
    """If the fitted rates are right, every score averages zero. Returns t-statistics by block."""
    keep = sims["buy"] == side
    _, b = np.unique(sims["t0"][keep] // int(block_seconds * SEC), return_inverse=True)
    out = {}
    for k in SCORES + ["weight"]:
        v = np.exp(sims["log_weight"][keep]) - 1 if k == "weight" else sims[k][keep]
        m = np.bincount(b, v) / np.bincount(b)
        se = m.std(ddof=1) / np.sqrt(len(m))
        out[k] = m.mean() / se if se > 0 else 0.0
    return pd.Series(out, name="t")


def weight_health(sims, side=True):
    """How much the reweighted answer leans on a few orders. Distrust it when ess < 0.5 or one order is above 1%."""
    w = np.exp(sims["log_weight"][sims["buy"] == side])
    return pd.Series({"ess": w.sum() ** 2 / (w**2).sum() / len(w), "largest": w.max() / w.sum(), "mean": w.mean()})


def sensitivity(sims, gammas, side=True):
    """Fill probability against an assumed cancel reaction: replay + gamma * lean, to first order.

    `lean` is in the attributes. A change of d in the fill probability needs gamma = d / lean, so a reader who
    distrusts the measured gamma can see how wrong it must be before the conclusion changes.
    """
    keep = sims["buy"] == side
    fill = sims["end"][keep] == ord("f")
    lean = float(np.mean(fill * (sims["s_cancel_ahead"][keep] + sims["s_cancel_behind"][keep])))
    out = pd.Series(fill.mean() + np.asarray(gammas) * lean, index=gammas, name="fill")
    out.attrs["lean"] = lean
    return out


def usual_rate(reps):
    """Average cancels per order-second at the best quotes, for Rates.spare."""
    c = [pd.DataFrame(r["counts"]).sum() for r in (reps if isinstance(reps, (list, tuple)) else [reps])]
    return float(sum(x["cancel"] for x in c) / sum(x["order_time"] for x in c))


def fills_on_grid(run, grid, side=True):
    """Orders, fills in plain replay, and fills at each exponent in `grid`. `run(g)` returns simulated orders; run(None) is replay."""
    count = lambda s: np.sum(s["end"][s["buy"] == side] == ord("f"))
    plain = run(None)
    return dict(orders=np.sum(plain["buy"] == side), replay=count(plain), thinned=np.array([count(run(g)) for g in grid]))


def corrected(sums, fills, grid, dose=False, draws=2000, seed=0, level=95):
    """Replay, corrected fill probability and the gap, with the uncertainty in the exponent carried through.

    `sums[d][s]` is identify.day_sums and `fills[d][s]` is fills_on_grid, for day d and stock s. Each draw picks
    whole days, the same ones for every stock because stocks share the market's bad days, estimates the exponent
    again from those days, and reads the fill probability at that exponent. `dose` uses the size-based exponent.
    The spread of the draws gives the standard error, and Student's t with days - 1 degrees of freedom gives the
    interval. `known` holds the exponent fixed, to show how much too narrow that would be.
    """
    from .identify import interval, pooled, spread
    days, stocks = len(sums), len(sums[0])

    def once(pick, fixed=None):
        out = []
        for s in range(stocks):
            g = pooled([sums[d][s] for d in pick], dose) if fixed is None else fixed[s]
            n = sum(fills[d][s]["orders"] for d in pick)
            y = sum(fills[d][s]["thinned"] for d in pick) / n
            out.append([g, sum(fills[d][s]["replay"] for d in pick) / n, np.interp(g, grid, y)])
        g, replay, thin = np.mean(out, axis=0)
        return g, replay, thin, replay - thin

    best = once(range(days))
    fixed = [pooled([sums[d][s] for d in range(days)], dose) for s in range(stocks)]
    pick = np.random.default_rng(seed).integers(0, days, (draws, days))
    full, known = (np.array([once(p, f) for p in pick]) for f in (None, fixed))
    best, (se, se_known) = np.array(best), (spread(x, days) for x in (full, known))
    (low, high), (known_low, known_high) = (interval(best, x, days, level) for x in (se, se_known))
    table = pd.DataFrame({"estimate": best, "se": se, "low": low, "high": high, "known_low": known_low, "known_high": known_high},
                         index=["exponent", "replay", "thinned", "gap"])
    return table


def power(se, true, margin, level=90):
    """The chance of each verdict, before any data are bought. `se` is the standard error you expect for the replay error."""
    half, at = norm.ppf(0.5 + level / 200) * se, lambda x: norm.cdf((x - true) / se)
    small = max(0.0, at(margin - half) - at(half - margin))
    matters = 1 - at(margin + half) + at(-margin - half)
    return pd.Series({"too small to matter": small, "matters": matters, "undecided": 1 - small - matters})


def verdict(low, high, margin):
    """Read a 90% interval against the smallest effect that matters (two one-sided tests at 5%).

    Failing to find an effect is not evidence that there is none; only an interval inside the margin is.
    """
    if -margin < low and high < margin:
        return "too small to matter"
    return "matters" if low > margin or high < -margin else "undecided"
