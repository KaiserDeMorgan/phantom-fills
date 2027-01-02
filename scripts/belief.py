"""How wrong is replay, given how much of the measured change is a real reaction? The table that leads the study.

    python3 scripts/belief.py        # about two minutes

Two generated markets look alike on the tape: cancelling falls after arrivals, by more after larger ones, and both
timing checks pass. In the first, all of it is a reaction. In the second, none of it is. The tape cannot say which one it
came from, so report the whole column and what a reader must believe to pick a row.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
from scripts.stress import EDGES, HORIZON, LAG, LOTS, MARKETS, SECONDS, config, place_effect, simulate
import queuelab as ql
from queuelab import correction as co, identify as idn

SHARES = np.array([1, 0.75, 0.5, 0.25, 0])

if __name__ == "__main__":
    out = {}
    for name in ("mixed order sizes", "news brings larger orders, slowly"):
        m = ql.Synth()
        m.limit, m.market, m.lag = 40, 12, LAG
        for k, v in MARKETS[name].items():
            setattr(m, k, v)
        tapes = []
        for d in range(4):
            tapes.append(str(Path(tempfile.mkdtemp()) / "day.itch"))
            ql.write_tape(tapes[-1], m, SECONDS, 100 + d)
        reps, place = [ql.replay(t, config(count_edges=EDGES)) for t in tapes], place_effect(tapes[0])
        g = idn.reaction(reps, 0.02, skip=LAG, place_slope=place, draws=50).exponent["dose"]
        rates, _, _ = co.fit_rates(reps, EDGES, place)
        days = [co.fills_on_grid(lambda x, t=t: simulate(t, rates, co.reaction({"cancel": x or 0.0}), thin=x is not None), g * SHARES) for t in tapes]
        n = sum(d["orders"] for d in days)
        error = 100 * (sum(d["replay"] for d in days) - sum(d["thinned"] for d in days)) / n
        truth = np.mean(np.concatenate([ql.truth(m, SECONDS, 100 + d, 2.0, HORIZON, LOTS, True, 100) for d in range(4)]))
        out[name] = error.round(1)
        print(f"{name}: measured exponent {g:.2f}, true {m.gamma}, true replay error {100 * (sum(d['replay'] for d in days) / n - truth):.1f} points", flush=True)
        for t in tapes:
            Path(t).unlink()
    print(pd.DataFrame(out, index=pd.Index([f"{s:.0%}" for s in SHARES], name="share that is a reaction")).to_string())
