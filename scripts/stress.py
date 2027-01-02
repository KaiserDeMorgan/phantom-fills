"""Try to break the method: markets that violate its assumptions, with the right answer known in each.

    python3 scripts/stress.py [days]

slope_g      the exponent read off queue sizes: long queues against short ones
event_g      the exponent measured at arrivals, crediting the whole change to the longer queue
dose_g       only the part that grows with the size of the arrival (markets with mixed order sizes)
late_g       the exponent 0.3 to 1 second after an arrival; near zero while event_g is not means others get used to it
trades_only  no cancel ever helps; with replay, this brackets the truth if others can only become more patient
naive        reweighting that takes slope_g as the reaction
reweighted   reweighting with the measured reaction and a baseline that follows recent activity
thinned      cancels on the tape thinned with the measured reaction (dose_g where there is one)
faded        the same, letting the exponent shrink with the time since we joined
made_up      share of kept orders whose later cancel the tape could not supply
"""
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import queuelab as ql
from queuelab import correction as co, hazards as hz, identify as idn

DAYS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
SECONDS, LOTS, HORIZON, LAG = 23_000, 4, 1.1, 0.002
MEMORY, PACE = [0.05, 0.5], [0.4, 0.55, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0]
LAGS = [0, 0.02, 0.1, 0.3, 1.0]
EDGES = list(np.r_[50, np.arange(150, 20_000, 100)].astype(float))
MARKETS = {
    "assumptions hold": dict(c0=1.3),
    "nobody reacts": dict(c0=1.15, gamma=0.0),
    "hidden regimes, nobody reacts": dict(c0=0.6, gamma=0.0, busy=3.0),
    "hidden regimes": dict(c0=0.75, busy=3.0),
    "cancels come in bursts": dict(c0=0.8, excite=0.5),
    "mixed order sizes": dict(c0=1.3, limit=20.0, mixed=True),
    "news moves everyone, nobody reacts": dict(c0=1.25, gamma=0.0, news=4.0),
    "the same news, mixed order sizes": dict(c0=1.25, gamma=0.0, news=4.0, limit=20.0, mixed=True),
    "news brings larger orders, slowly": dict(c0=1.25, gamma=0.0, news=4.0, limit=20.0, mixed=True, tilt=0.8, hold=0.005),
    "others get used to us": dict(c0=1.5, fade=0.3),
    "the back cancels more": dict(c0=1.19, slope=2.0),
    "others step in front of us": dict(c0=1.3, undercut=0.5),
}


def config(**kw):
    c = ql.Config()
    c.symbol = "SYNT"
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def simulate(tape, rates, g, **kw):
    s = ql.replay(tape, config(**kw, sim_every=ql.SEC, horizon=int(HORIZON * ql.SEC), sim_shares=100 * LOTS, rates=rates, gamma=g))["sims"]
    live = s["px"] == 500_000  # when the live queue is empty the best bid is the static order below it
    return {k: v[live] for k, v in s.items()}


def trades_only(tapes):
    """Fill probability if no cancel ever helped us: the lowest it can be when others react by staying longer."""
    s = co.pool([simulate(t, ql.Rates(), co.reaction({"cancel": -1e6}), thin=True) for t in tapes])
    return np.mean(s["end"][s["buy"]] == ord("f"))


def place_effect(tape):
    seen = hz.landmarks(ql.replay(tape, config(snap_every=2 * ql.SEC)))
    return float(hz.cancel_model(seen[seen["queue"] < 100_000], window=0.02).params["place"])  # drops the static ask


def run(job):
    name, change = job
    m = ql.Synth()
    m.limit, m.market, m.lag = 40, 12, LAG
    for k, v in change.items():
        setattr(m, k, v)
    tapes = []
    for day in range(DAYS):
        tapes.append(str(Path(tempfile.mkdtemp()) / "day.itch"))
        ql.write_tape(tapes[-1], m, SECONDS, 100 + day)
    memory = dict(memory=MEMORY, pace_edges=PACE)
    reps = [ql.replay(t, config(count_edges=EDGES)) for t in tapes]
    place = place_effect(tapes[0])
    plain, slope, _ = co.fit_rates(reps, EDGES)
    paced, _, _ = co.fit_rates([ql.replay(t, config(count_edges=EDGES, **memory)) for t in tapes], EDGES, place, memories=len(MEMORY))
    # Others see a new size only after LAG, so inside LAG nothing should change. Place acts at once here, so it is removed.
    event, floor = idn.reaction(reps, 0.02, skip=LAG, place_slope=place), idn.reaction(reps, LAG, place_slope=place)
    late = idn.fading(reps, LAGS)
    z = lambda t, k: t.exponent[k] / t.se[k]
    chosen = "dose" if "dose" in event.index else "reaction"
    row = {"true_g": m.gamma, "slope_g": slope["cancel"], "event_g": event.exponent["reaction"], "event_se": event.se["reaction"],
           "dose_g": event.exponent.get("dose", np.nan), "dose_se": event.se.get("dose", np.nan),
           "late_g": late.exponent.iloc[-1], "late_se": late.se.iloc[-1], "placebo_z": z(event, "placebo"),
           "floor_z": z(floor, "reaction"), "dose_floor_z": z(floor, "dose") if "dose" in floor.index else np.nan,
           "tipping": event.attrs["tipping"], "place": place,
           "truth": np.mean(np.concatenate([ql.truth(m, SECONDS, 100 + d, 2.0, HORIZON, LOTS, True, 100) for d in range(DAYS)])),
           "trades_only": trades_only(tapes)}
    plain.place_slope = place
    g = co.reaction({"cancel": slope["cancel"]})
    row["naive"] = co.estimates(co.pool([simulate(t, plain, g) for t in tapes]), g, 60).estimate["reweighted"]
    g = co.reaction({"cancel": event.exponent[chosen]})
    sims = co.pool([simulate(t, paced, g, **memory) for t in tapes])
    thinned = co.pool([simulate(t, plain, g, thin=True) for t in tapes])
    curve = dict(fade_edges=LAGS[1:-1], fade=idn.shrink(event.exponent[chosen], late))
    faded = co.pool([simulate(t, plain, g, thin=True, **curve) for t in tapes])
    e, health = co.estimates(sims, g, 60, thinned), co.weight_health(sims)
    row |= e.estimate[["replay", "reweighted", "thinned"]].to_dict()
    row |= {"faded": co.estimates(sims, g, 60, faded).estimate["thinned"], "thinned_half": (e.high - e.low)["thinned"] / 2,
            "made_up": thinned["made_up"].sum() / max(thinned["stayed"].sum(), 1), "weight_t": co.diagnose(sims, 60)["weight"],
            "ess": health["ess"], "largest": health["largest"], "lean": co.sensitivity(sims, [0.0]).attrs["lean"],
            "queue": np.median(reps[0]["tob"]["bsz"])}
    return pd.Series(row, name=name)


if __name__ == "__main__":
    with Pool(2, maxtasksperchild=1) as pool:
        t = pd.DataFrame(pool.imap(run, MARKETS.items(), chunksize=1))
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(t.astype(float).round(3).to_string())
    t.round(4).to_csv(Path(__file__).resolve().parents[1] / "results" / f"stress_{DAYS}_days.csv")
