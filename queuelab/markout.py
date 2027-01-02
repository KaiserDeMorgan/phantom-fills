"""Profit after a fill, for one day in memory. store.profit_by_day does the same join over saved days."""
import numpy as np
import pandas as pd


def profit_after(sims, tob, wait):
    """Mid-price `wait` nanoseconds after each fill, minus the fill price, signed so that gains are positive.

    In price units of $0.0001. Orders that never filled count as zero, so avoiding fills earns nothing.
    """
    i = np.searchsorted(tob["t"], sims["t1"] + wait, side="right") - 1
    mid = (tob["bid"][i] + tob["ask"][i]) / 2
    return np.where(sims["end"] == ord("f"), np.where(sims["buy"], 1, -1) * (mid - sims["px"]), 0.0)


def composition(replay, thinned, tob, wait):
    """What the fills that only happen in plain replay are worth, against the ones that survive the correction.

    Both arguments are the same simulated orders. With an exponent of zero or less the correction can only delay or
    remove fills, so the difference in value per order is  share(phantom) * profit(phantom)  plus the change in
    profit on fills that come later.
    """
    order = lambda s: np.lexsort((s["buy"], s["t0"]))
    a, b = order(replay), order(thinned)
    if not (np.array_equal(replay["t0"][a], thinned["t0"][b]) and np.array_equal(replay["buy"][a], thinned["buy"][b])):
        raise ValueError("not the same orders")
    x, y = profit_after(replay, tob, wait)[a], profit_after(thinned, tob, wait)[b]
    f, g = replay["end"][a] == ord("f"), thinned["end"][b] == ord("f")
    rows = {}
    for name, k, v in (("real", f & g, y), ("phantom", f & ~g, x), ("extra", ~f & g, y)):
        rows[name] = [k.mean(), v[k].mean() if k.any() else np.nan, (v[k] > 0).mean() if k.any() else np.nan]
    rows["value per order"] = [np.nan, x.mean() - y.mean(), np.nan]
    return pd.DataFrame(rows, index=["share", "profit", "favourable"]).T
