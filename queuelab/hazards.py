"""Project 3: who leaves the queue, from where, and what the usual fill estimate gets wrong."""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import SEC

CANCEL, REPLACE, FILL = ord("c"), ord("r"), ord("f")


def landmarks(rep):
    """One row per (snapshot, resting order), with what happened to the order next."""
    s, lives = pd.DataFrame(rep["snaps"]), rep["lives"]
    i = s["life"].to_numpy()
    s["place"] = (s["rank"] + 0.5) / s["orders"]  # 0 = front, 1 = back
    s["age"] = (s["t"] - lives["t0"][i]) / SEC
    left = lives["fate"][i] != 0
    s["wait"] = np.where(left, (lives["t1"][i] - s["t"]) / SEC, np.inf)
    s["fate"] = lives["fate"][i]
    return s


def cancel_model(lm, window):
    """Cancel rate per order-second against queue size, place and age.

    A Poisson regression with exposure as an offset is a piecewise-constant hazard model.
    Keep `window` no longer than the gap between snapshots so that no second is counted twice.
    Standard errors are clustered by snapshot, because orders in one queue share its fate.
    """
    d = lm
    exposure = np.minimum(d["wait"], window)
    event = (d["wait"] <= window) & d["fate"].isin((CANCEL, REPLACE))
    x = pd.DataFrame({
        "const": 1.0,
        "log_queue": np.log(d["queue"] / 100),
        "place": d["place"] - 0.5,
        "log_age": np.log(np.maximum(d["age"], 1e-3)),
    })
    ok = exposure > 0
    return sm.GLM(event[ok].astype(float), x[ok], family=sm.families.Poisson(), offset=np.log(exposure[ok])).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["t"][ok])[0]})


def fill_curves(duration, fate, grid):
    """Two estimates of P(filled by t) from order lives.

    `ignore`  treats cancellations as random dropouts (Kaplan-Meier).
    `compete` treats them as a competing exit (Aalen-Johansen).
    """
    order = np.argsort(duration, kind="stable")
    d, f = np.asarray(duration)[order], np.asarray(fate)[order]
    at_risk = len(d) - np.arange(len(d))
    fill, leave = f == FILL, np.isin(f, (FILL, CANCEL, REPLACE))
    km = 1 - np.cumprod(1 - fill / at_risk)
    alive = np.cumprod(1 - leave / at_risk)
    aj = np.cumsum(np.r_[1.0, alive[:-1]] * fill / at_risk)
    at = np.searchsorted(d, grid, side="right") - 1
    pick = lambda c: np.where(at >= 0, c[np.maximum(at, 0)], 0.0)
    return {"ignore": pick(km), "compete": pick(aj)}
