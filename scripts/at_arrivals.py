"""Two tables from the study: the size of the arrival separates a reaction from news, and whether a reaction lasts.

    python3 scripts/at_arrivals.py        # about one minute
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import queuelab as ql
from queuelab import hazards as hz
from queuelab import identify as idn

LAG = 0.002
MIXED = dict(limit=20.0, mixed=True)


def days(**change):
    """Four generated days, and the effect of place in the queue, measured on the first."""
    m = ql.Synth()
    m.limit, m.market, m.lag = 40, 12, LAG
    for k, v in change.items():
        setattr(m, k, v)
    out, place = [], None
    for d in range(4):
        path = str(Path(tempfile.mkdtemp()) / "day.itch")
        ql.write_tape(path, m, 23_000, 100 + d)
        c = ql.Config()
        c.symbol = "SYNT"
        out.append(ql.replay(path, c))
        if place is None:
            c.snap_every = 2 * ql.SEC
            seen = hz.landmarks(ql.replay(path, c))
            place = float(hz.cancel_model(seen[seen["queue"] < 100_000], window=0.02).params["place"])
        Path(path).unlink()
    return out, place


if __name__ == "__main__":
    for name, change in (("news, nobody reacts", dict(c0=1.25, gamma=0.0, news=4.0)), ("news, people react", dict(c0=1.25, news=4.0)), ("no news, people react", dict(c0=1.3)),
                         ("larger orders on news*", dict(c0=1.25, gamma=0.0, news=4.0, tilt=0.8, hold=0.005))):
        reps, place = days(**MIXED, **change)
        r = idn.reaction(reps, 0.02, skip=LAG, place_slope=place, draws=200)
        print(f"{name:24s} plain {r.exponent['reaction']:+.2f} ({r.se['reaction']:.2f})   size-based {r.exponent['dose']:+.2f} ({r.se['dose']:.2f})", flush=True)
    print("* nobody reacts in this market; the size-based estimate is wrong and both timing checks pass", flush=True)
    for name, change in (("lasting", dict(c0=1.3)), ("fading over 0.3 s", dict(c0=1.5, fade=0.3))):
        print(f"\n{name}\n{idn.fading(days(**change)[0], [0, 0.02, 0.1, 0.3, 1.0]).round(2).to_string(index=False)}", flush=True)
