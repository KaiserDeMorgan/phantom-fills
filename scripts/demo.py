"""The whole study on one synthetic market whose answers are known, then the follow-up's solver on an invented model.

Takes about three minutes.

    python3 scripts/demo.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import queuelab as ql
from queuelab import correction as co, hazards as hz, identify as idn, stopping as st

SECONDS, SEED = 21_600, 5
EDGES = list(np.r_[50, np.arange(150, 8000, 100)].astype(float))

market = ql.Synth()
market.limit, market.market, market.c0, market.gamma, market.slope = 40, 12, 1.19, -0.7, 2.0
tape = str(Path(tempfile.mkdtemp()) / "synth.itch")
ql.write_tape(tape, market, SECONDS, SEED)


def config(**kw):
    c = ql.Config()
    c.symbol = "SYNT"
    for k, v in kw.items():
        setattr(c, k, v)
    return c


rep = ql.replay(tape, config(count_edges=EDGES, snap_every=ql.SEC // 5))
lm = hz.landmarks(rep)
lm = lm[lm["queue"] < 100_000]  # drop the static ask
print(f"{rep['messages']:,} messages, front of queue hit by {rep['front_hits'] / rep['executions']:.1%} of executions")
print(f"typical queue: {lm.groupby('t')['queue'].first().median():,.0f} shares\n")

print("1  Who cancels, and from where")
m = hz.cancel_model(lm, window=0.02)
slope = float(m.params["place"])
print(f"  place effect {slope:.2f} (se {m.bse['place']:.2f}), truth {market.slope}")
print(f"  back quarter cancels {np.exp(0.75 * slope):.1f} times as often as the front quarter, truth {np.exp(0.75 * market.slope):.1f}")
L = rep["lives"]
mine = L["buy"] & (L["t0"] > 34_200 * ql.SEC) & (L["shares"] == 100) & (L["fate"] != 0)
grid = np.array([0.5, 1.0, 1.5])
curves = hz.fill_curves((L["t1"][mine] - L["t0"][mine]) / ql.SEC, L["fate"][mine], grid)
rates, gamma, _ = co.fit_rates(rep, EDGES, place_slope=slope)
g = co.reaction(gamma)
for i, h in enumerate(grid):
    s = ql.replay(tape, config(sim_every=ql.SEC, horizon=int(h * ql.SEC)))["sims"]
    never = np.mean(s["end"][s["buy"]] == ord("f"))
    print(f"  filled within {h:.1f}s: ignoring why orders leave {curves['ignore'][i]:.1%}, "
          f"never-cancelled order {never:.1%}, real orders {curves['compete'][i]:.1%}")

print("\n2  How cancelling changes when an order joins")
seen = idn.reaction(rep, 0.02, place_slope=slope)
print(f"  at arrivals {seen.exponent['reaction']:.2f} (se {seen.se['reaction']:.2f}), truth {market.gamma}")
print(f"  placebo before the arrival {seen.exponent['placebo']:.2f} (se {seen.se['placebo']:.2f}), should be zero")
print(f"  any other cause that moved cancelling by {seen.attrs['tipping']:+.1%} at the same moment would explain all of it")
late = idn.fading(rep, [0, 0.02, 0.1, 0.3, 1.0])
print("  exponent at 0-20 ms, 20-100 ms, 0.1-0.3 s, 0.3-1 s:", ", ".join(f"{x:.2f}" for x in late.exponent), "(here the early ones include the gain in place)")
print(f"  slope across queue sizes {gamma['cancel']:.2f}, which is only right because this market has no hidden regimes")
g = co.reaction({"cancel": seen.exponent["reaction"]})

print("\n3  Replayed fills against the known counterfactual")
rows = []
for lots, h in ((1, 0.9), (2, 0.95), (4, 1.1), (8, 1.4)):
    s = ql.replay(tape, config(sim_every=2 * ql.SEC, horizon=int(h * ql.SEC), sim_shares=100 * lots, rates=rates, gamma=g))["sims"]
    e = co.estimates(s, g, 60, ql.replay(tape, config(sim_every=2 * ql.SEC, horizon=int(h * ql.SEC), sim_shares=100 * lots, thin=True, rates=rates, gamma=g))["sims"])
    truth = np.mean(ql.truth(market, SECONDS, SEED, 2.0, h, lots, True, 200))
    rows.append([lots, h, truth, *e["estimate"], e.low["thinned"], e.high["thinned"], co.weight_health(s)["ess"]])
t = pd.DataFrame(rows, columns=["lots", "seconds", "truth", "replay", "first_order", "reweighted", "thinned", "thinned_low", "thinned_high", "ess"])
print(t.round(3).to_string(index=False))

print("\n4  Follow-up: what a signal adds to the cancel rule, against delay")
fill = np.array([3.0, 1.5, 0.8])
delays = [0, 1e-4, 1e-3, 1e-2, 0.03, 0.1, 0.3, 1, 3]
out = {}
for life in (1.0, 5.0):
    model = st.Model(8, np.array([fill + 0.25 * a for a in range(9)]), fill, np.array([0.5, 0.05, 0.01]), np.array([0.01, 0.05, 0.4]),
                     np.array([[-1, 1, 0], [0.5, -1, 0.5], [0, 1, -1]]) / life, np.array([-0.4, 0.7, 1.1]), -1.0)
    out[f"signal lasts {life:g}s"] = [st.solve(model, d)[0][-3:] @ st.signal_mix(model) - st.best_blind(model, d)[0] for d in delays]
p = pd.DataFrame(out, index=pd.Index(delays, name="delay_s"))
print((p / p.iloc[0]).round(3).to_string())
print("  gain at zero delay, half-spreads per order:", p.iloc[0].round(3).to_dict())
