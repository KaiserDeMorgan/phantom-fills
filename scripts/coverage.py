"""How often do 95% intervals for the replay error contain the truth?

    python3 scripts/coverage.py [days]        # about fifteen minutes for a pool of 2,400 generated days

Each study draws its days at random from the pool. Three intervals are compared: Student's t with the exponent
estimated again in every draw (what `corrected` reports), percentiles of the same draws, and Student's t with the
exponent treated as known.
"""
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import queuelab as ql
from queuelab import correction as co, identify as idn

POOL = int(sys.argv[1]) if len(sys.argv) > 1 else 2_400
STUDIES, SECONDS, LOTS, HORIZON, LAG = 600, 1_800, 4, 1.1, 0.002
GRID = np.array([-2.2, -1.5, -0.8, -0.2, 0.6])

market = ql.Synth()
market.limit, market.market, market.c0, market.lag = 40, 12, 1.3, LAG


def day(seed):
    path = str(Path(tempfile.mkdtemp()) / "day.itch")
    ql.write_tape(path, market, SECONDS, seed)

    def config(**kw):
        c = ql.Config()
        c.symbol = "SYNT"
        for k, v in kw.items():
            setattr(c, k, v)
        return c

    rep = ql.replay(path, config(count_edges=[50.0, 20_000.0]))
    rates = ql.Rates()
    rates.spare = co.usual_rate(rep)
    base = dict(sim_every=ql.SEC, horizon=int(HORIZON * ql.SEC), sim_shares=100 * LOTS, close=(34_200 + SECONDS - 2) * ql.SEC)

    def run(g):
        s = ql.replay(path, config(**base, **({} if g is None else dict(thin=True, gamma=[g, g, 0, 0], rates=rates))))["sims"]
        live = s["px"] == 500_000
        return {k: v[live] for k, v in s.items()}

    out = idn.day_sums(rep, 0.02, skip=LAG), co.fills_on_grid(run, GRID)
    Path(path).unlink()
    return out


def study(job):
    seed, size = job
    rng = np.random.default_rng(seed)
    days = [pool_of_days[i] for i in rng.choice(len(pool_of_days), size, replace=False)]
    sums, fills = zip(*days)
    t = co.corrected([[x] for x in sums], [[x] for x in fills], GRID, draws=300, seed=seed).loc["gap"]
    draws = [once(sums, fills, pick) for pick in rng.integers(0, size, (300, size))]
    return [t.estimate, t.low, t.high, *np.percentile(draws, [2.5, 97.5]), t.known_low, t.known_high]


def once(sums, fills, pick):
    g, n = idn.pooled([sums[i] for i in pick]), sum(fills[i]["orders"] for i in pick)
    return sum(fills[i]["replay"] for i in pick) / n - np.interp(g, GRID, sum(fills[i]["thinned"] for i in pick) / n)


def gap(seed):
    return np.mean(ql.truth(market, SECONDS, seed, 1.0, HORIZON, LOTS, False, 40)) - np.mean(ql.truth(market, SECONDS, seed, 1.0, HORIZON, LOTS, True, 40))


if __name__ == "__main__":
    with Pool(2, maxtasksperchild=50) as pool:
        truth = np.mean(pool.map(gap, range(100)))
        pool_of_days = pool.map(day, range(10_000, 10_000 + POOL), chunksize=8)
    print(f"true replay error {truth:.4f}, {STUDIES} studies of each size")
    with Pool(2) as pool:  # started after the pool of days exists, so that every worker has it
        for size in (12, 40):
            r = np.array(pool.map(study, [(1_000 * size + i, size) for i in range(STUDIES)], chunksize=10))
            line = [f"{name} {np.mean((r[:, k] <= truth) & (truth <= r[:, k + 1])):.0%} (width {np.mean(r[:, k + 1] - r[:, k]):.4f})"
                    for name, k in (("t", 1), ("percentiles", 3), ("exponent known", 5))]
            print(f"{size} days: mean estimate {r[:, 0].mean():.4f}, coverage: " + ", ".join(line), flush=True)
