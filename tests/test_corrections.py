"""Checks aimed at specific objections: exactness, bounds, selection, news, fading, uncertainty, data formats, damage."""
import struct

import numpy as np
import pytest

import dbn_files
import itch_random
import queuelab as ql
from exact import fill_probability
from queuelab import correction as co, identify as idn, markout as mk
from test_engine import config
from test_projects import EDGES, synthetic

LOT, LEVEL = 100, 500_000
END = itch_random.OPEN + 1_500_000  # the random streams last about 1.5 milliseconds


def little_queues(path, ahead, behind, limit, market, c, g, seconds, n, seed):
    """`n` separate tiny queues on one tape, four seconds apart, each ready when a simulated order joins."""
    rng, out, last = np.random.default_rng(seed), [], [10]
    start = 34_200 * ql.SEC

    def write(kind, ts, body):
        m = kind + struct.pack(">HH", 1, 0) + int(ts).to_bytes(6, "big") + body
        out.append(struct.pack(">H", len(m)) + m)

    def add(ts, side, shares, px):
        last[0] += 1
        write(b"A", ts, struct.pack(">QcI", last[0], side, shares) + b"SYNT    " + struct.pack(">I", px))
        return last[0]

    write(b"R", 1, b"SYNT    " + b" " * 20)
    below = add(start - ql.SEC, b"B", 10**8, LEVEL - 100)
    add(start - ql.SEC, b"S", 10**8, LEVEL + 100)
    for k in range(n):
        t0, t = start + 4 * k * ql.SEC, 0.0
        q = [add(t0 - ql.SEC // 2 + i, b"B", LOT, LEVEL) for i in range(ahead)] + [add(t0 + 1 + i, b"B", LOT, LEVEL) for i in range(behind)]
        while True:
            rates = np.array([limit, market, c * len(q) ** (g + 1) if q else 0.0])
            t += rng.exponential(1 / rates.sum())
            if t > seconds:
                break
            what, ts = rng.choice(3, p=rates / rates.sum()), t0 + 100 + t * ql.SEC
            if what == 0:
                q.append(add(ts, b"B", LOT, LEVEL))
            elif what == 1:
                write(b"E", ts, struct.pack(">QIQ", q.pop(0) if q else below, LOT, 0))
            else:
                write(b"D", ts, struct.pack(">Q", q.pop(rng.integers(len(q)))))
        for i in q:
            write(b"D", t0 + (seconds + 0.5) * ql.SEC, struct.pack(">Q", i))
    open(path, "wb").write(b"".join(out))


@pytest.mark.parametrize("case", [(2, 0, 0.0, 1.0, 1.0, -0.7, 1.0), (2, 0, 2.0, 1.0, 1.0, -0.7, 1.0), (3, 2, 3.0, 1.0, 1.0, -0.3, 2.0),
                                  (2, 0, 0.0, 0.5, 3.0, -0.7, 3.0)])
def test_both_corrections_match_the_exact_answer_in_a_tiny_queue(tmp_path, case):
    """Two or three orders ahead, solved as a Markov chain.

    The last case fails by thirteen points if kept orders stop leaving once the tape's own queue is empty.
    """
    *shape, c, g, seconds = case
    path, n = str(tmp_path / "t.itch"), 40_000
    little_queues(path, *shape, c, g, seconds, n, seed=1)
    r = ql.Rates()
    r.q_edges = [50.0 + 100 * i for i in range(40)]
    r.cancel = [c * (i + 1) ** g for i in range(39)]
    r.market, r.limit = [shape[3]] * 39, [shape[2]] * 39
    base = dict(sim_every=4 * ql.SEC, horizon=int(seconds * ql.SEC) + 100, close=10**15, rates=r)
    fill = {}
    for name, kw in (("replay", {}), ("thinned", dict(thin=True, gamma=[g, g, 0, 0])), ("weighted", dict(gamma=[g, g, 0, 0]))):
        s = ql.replay(path, config("SYNT", **base, **kw))["sims"]
        k = s["buy"] & (s["px"] == LEVEL)
        fill[name] = np.mean((s["end"][k] == ord("f")) * (np.exp(s["log_weight"][k]) if name == "weighted" else 1))
    unseen, seen = (fill_probability(*shape, c, g, seconds, v) for v in (False, True))
    noise = 4 * np.sqrt(seen * (1 - seen) / n)
    assert abs(fill["replay"] - unseen) < noise
    assert abs(fill["thinned"] - seen) < noise
    assert abs(fill["weighted"] - seen) < 1.5 * noise


def test_the_first_order_score_is_the_slope_in_the_exponent(tmp_path):
    """d(fill)/d(gamma) at zero. With v/Q in place of log(1 + v/Q) this fails: the order is half the queue here."""
    shape, c, seconds, n, path = (2, 0, 0.0, 1.0), 1.0, 1.0, 40_000, str(tmp_path / "t.itch")
    little_queues(path, *shape, c, 0.0, seconds, n, seed=2)
    r = ql.Rates()
    r.q_edges = [50.0 + 100 * i for i in range(40)]
    r.cancel, r.market, r.limit = [c] * 39, [shape[3]] * 39, [shape[2]] * 39
    s = ql.replay(path, config("SYNT", sim_every=4 * ql.SEC, horizon=int(seconds * ql.SEC) + 100, close=10**15, rates=r))["sims"]
    k = s["buy"] & (s["px"] == LEVEL)
    lean = co.sensitivity({name: v[k] for name, v in s.items()}, [0.0]).attrs["lean"]
    # c q^g seen by others is c (1 + 1/q)^g q^g, so take the q^g away again by differencing seen and unseen
    d = 1e-3
    slope = sum(sign * (fill_probability(*shape, c, sign * d, seconds, True) - fill_probability(*shape, c, sign * d, seconds, False)) for sign in (1, -1)) / (2 * d)
    assert lean == pytest.approx(slope, abs=0.006)


@pytest.mark.parametrize("seed", range(6))
def test_bounds_hold_order_by_order(tmp_path, seed):
    """If others only become more patient, no single order fills sooner than in replay or later than on trades alone."""
    path = str(tmp_path / "r.itch")
    itch_random.stream(path, 4000, seed)
    r = ql.Rates()
    r.spare = 1.0
    ends = []
    for kw in ({}, dict(thin=True, gamma=[-0.7, -0.7, 0, 0], rates=r), dict(thin=True, gamma=[-1e6, -1e6, 0, 0])):
        s = ql.replay(path, config("TEST", sim_every=10_000, horizon=400_000, sim_shares=250, close=END, **kw))["sims"]
        i = np.lexsort((s["buy"], s["t0"]))
        ends.append(np.where(s["end"][i] == ord("f"), s["t1"][i], np.iinfo(np.int64).max))
    assert (ends[0] < np.iinfo(np.int64).max).sum() > 20
    assert (ends[0] <= ends[1]).all() and (ends[1] <= ends[2]).all()


def test_an_opposite_quote_fills_only_its_own_size(tmp_path):
    out = [itch_random.frame("R", 1, b"SYNT    " + b" " * 20)]
    add = lambda ts, i, side, sh, px: out.append(itch_random.frame("A", 34_200 * ql.SEC + ts, struct.pack(">QcI", i, side, sh) + b"SYNT    " + struct.pack(">I", px)))
    add(0, 1, b"B", 100, 500_000); add(1, 2, b"S", 100, 500_100)
    out.append(itch_random.frame("D", 34_200 * ql.SEC + 100, struct.pack(">Q", 1)))   # the bid goes; ours would be alone
    add(200, 3, b"S", 100, 500_000)                                                   # 100 offered at our price
    add(10**6, 4, b"B", 100, 499_000)
    path = str(tmp_path / "o.itch")
    open(path, "wb").write(b"".join(out))
    for want, how in ((100, "f"), (300, "h")):
        s = ql.replay(path, config("SYNT", sim_every=50, horizon=500, sim_shares=want, close=34_200 * ql.SEC + 551))["sims"]
        k = s["buy"] & (s["t0"] == 34_200 * ql.SEC + 50)
        assert [chr(x) for x in s["end"][k]] == [how]


def test_databento_files_replay_exactly_like_itch(tmp_path):
    for seed in range(5):
        a, b = str(tmp_path / "r.itch"), str(tmp_path / "r.dbn")
        itch_random.stream(a, 3000, seed)
        dbn_files.convert(a, b)
        kw = dict(sim_every=50_000, horizon=400_000, snap_every=100_000, close=END)
        x, y = ql.replay(a, config("TEST", **kw)), ql.replay(b, config("TEST", midnight=dbn_files.DAY, **kw))
        for table in ("tob", "lives", "trims", "snaps", "sims"):
            for col in x[table]:
                np.testing.assert_array_equal(x[table][col], y[table][col])
        assert x["executions"] == y["executions"] > 0


def test_counting_only_survivors_would_empty_the_earlier_window(tmp_path):
    """The objection: orders present at the arrival cannot have cancelled before it. The estimator does not do that."""
    path = str(tmp_path / "a.itch")
    ql.write_tape(path, synthetic(c0=1.3), 4_000, 3)
    w = idn.windows(ql.replay(path, config("SYNT")), [-0.02, 0, 0.02])
    before, after = w["cancels"].sum(0) / w["exposure"].sum(0)
    assert before > 0 and abs(np.log(after / before)) < 0.1


def test_nothing_happens_at_matched_moments_without_an_arrival(tmp_path):
    path = str(tmp_path / "a.itch")
    ql.write_tape(path, synthetic(c0=1.3), 21_600, 3)
    c = idn.controls(ql.replay(path, config("SYNT")), 0.02, skip=0.002)
    assert c["arrivals"] < -0.015 and abs(c["controls"]) < 0.008


def test_size_of_the_arrival_separates_a_reaction_from_news(tmp_path):
    days = []
    for d in range(3):
        path = str(tmp_path / f"{d}.itch")
        ql.write_tape(path, synthetic(c0=1.25, gamma=0.0, news=4.0, limit=20.0, mixed=True), 21_600, d)
        days.append(ql.replay(path, config("SYNT")))
    r = idn.reaction(days, 0.02, skip=0.002, draws=100)
    assert r.exponent["reaction"] < -4 * r.se["reaction"]     # nobody reacts, yet the plain measure says they do
    assert abs(r.exponent["dose"]) < 4 * r.se["dose"]
    sums = [idn.day_sums(d, 0.02, skip=0.002) for d in days]
    for dose, name in ((False, "reaction"), (True, "dose")):
        assert abs(idn.pooled(sums, dose) - r.exponent[name]) < r.se[name]


def test_news_that_brings_larger_orders_passes_every_check_and_is_wrong(tmp_path):
    """A known failure, kept here so that nobody forgets it. Nobody reacts in this market."""
    days = []
    for d in range(3):
        path = str(tmp_path / f"{d}.itch")
        ql.write_tape(path, synthetic(c0=1.25, gamma=0.0, news=4.0, limit=20.0, mixed=True, tilt=0.8, hold=0.005), 21_600, d)
        days.append(ql.replay(path, config("SYNT")))
    r, early = idn.reaction(days, 0.02, skip=0.002, draws=100), idn.reaction(days, 0.002, draws=100)
    assert r.exponent["dose"] < -10 * r.se["dose"]                             # a large and precise "reaction"
    assert abs(r.exponent["placebo"]) < 3 * r.se["placebo"]                    # and nothing objects
    assert abs(early.exponent["dose"]) < 3 * early.se["dose"]


def test_fading_is_seen_and_a_lasting_reaction_is_not_mistaken_for_it(tmp_path):
    left = {}
    for name, change in (("lasting", dict(c0=1.3)), ("fading", dict(c0=1.5, fade=0.3))):
        path = str(tmp_path / f"{name}.itch")
        ql.write_tape(path, synthetic(**change), 21_600, 1)
        left[name] = idn.shrink(-1.0, idn.fading(ql.replay(path, config("SYNT")), [0, 0.02, 0.1, 0.3, 1.0], draws=50))[-1]
    assert left["lasting"] < -0.7 and left["fading"] > -0.3


def test_uncertainty_in_the_exponent_widens_the_interval():
    rng, grid = np.random.default_rng(0), np.linspace(-2, 0, 9)
    sums, fills = [], []
    for _ in range(30):
        before = rng.poisson(20_000)
        sums.append([dict(level=np.array([0.05]), after=np.array([rng.poisson(20_000 * np.exp(-0.7 * 0.05))]), before=before, eb=1.0, ea=1.0)])
        fills.append([dict(orders=2_000, replay=500, thinned=500 + 100 * grid)])
    t = co.corrected(sums, fills, grid)
    assert t.high["gap"] - t.low["gap"] > 5 * (t.known_high["gap"] - t.known_low["gap"]) + 0.001
    assert t.low["exponent"] < -0.7 < t.high["exponent"]


def test_no_significant_effect_is_not_the_same_as_no_effect():
    assert co.verdict(-0.5, 0.4, 0.2) == "undecided"
    assert co.verdict(-0.05, 0.04, 0.2) == "too small to matter"
    assert co.verdict(-0.9, -0.4, 0.2) == "matters"


def test_power_matches_counting_verdicts():
    rng = np.random.default_rng(0)
    for se, true in ((0.3, 0.0), (0.3, 0.5), (0.47, 1.5)):
        best = rng.normal(true, se, 20_000)
        said = [co.verdict(x - 1.6449 * se, x + 1.6449 * se, 1.0) for x in best]
        for name, p in co.power(se, true, 1.0).items():
            assert abs(said.count(name) / len(said) - p) < 0.015


def test_value_error_is_the_phantom_fills_plus_later_fills():
    tob = {"t": np.array([0, 10, 20]), "bid": np.array([100, 98, 96]), "ask": np.array([102, 100, 98])}
    sims = lambda t1, end: {"t0": np.array([1, 2, 3]), "t1": np.array(t1), "px": np.array([100] * 3), "buy": np.array([True] * 3), "end": np.frombuffer(end, np.int8)}
    r = mk.composition(sims([5, 5, 5], b"ffh"), sims([15, 30, 30], b"fhh"), tob, 0)
    assert r.share["phantom"] == pytest.approx(1 / 3) and r.profit["phantom"] == 1 and r.profit["real"] == -1
    assert r.profit["value per order"] == pytest.approx((1 + 1) / 3 - (-1) / 3)


def test_t_intervals_cover_with_few_days_and_percentiles_do_not():
    rng, days, hits = np.random.default_rng(0), 8, np.zeros(2)
    for _ in range(1500):
        x = rng.normal(size=days)
        boot = x[rng.integers(0, days, (400, days))].mean(1)
        low, high = idn.interval(x.mean(), idn.spread(boot, days), days)
        a, b = np.percentile(boot, [2.5, 97.5])
        hits += [low <= 0 <= high, a <= 0 <= b]
    t, percentile = hits / 1500
    assert 0.935 < t < 0.965 and percentile < 0.92


def test_a_replaced_order_leaves_its_place_and_counts_as_a_cancel():
    q = idn._Queue(np.array([0, 0, 0, 0]), np.array([50, 60, 70, 0]), np.frombuffer(b"crf\0", np.int8), 10)
    assert list(q.cancels) == [50, 60]


def test_halts_are_reported(tmp_path):
    path = str(tmp_path / "h.itch")
    state = lambda ts, code: itch_random.frame("H", ts, b"SYNT    " + code + b" " * 5)
    open(path, "wb").write(itch_random.frame("R", 1, b"SYNT    " + b" " * 20) + state(2, b"T") + state(10**13, b"H") + state(2 * 10**13, b"T"))
    assert ql.replay(path, config("SYNT"))["halts"]["state"].tobytes() == b"THT"


def test_a_databento_day_may_open_with_the_evening_before(tmp_path):
    """Files cover a UTC day, so in New York they start with orders still resting from the evening before."""
    a, b = str(tmp_path / "r.itch"), str(tmp_path / "r.dbn")
    itch_random.stream(a, 500, 1)
    dbn_files.convert(a, b)
    data = open(b, "rb").read()
    head = 8 + struct.unpack_from("<I", data, 4)[0]
    old = b"".join(dbn_files.record(-5 * 3600 * ql.SEC + i, 10**6, 100_000, 100, k, "B", 0) for i, k in enumerate("AC"))
    open(b, "wb").write(data[:head] + old + data[head:])
    x, y = ql.replay(a, config("TEST")), ql.replay(b, config("TEST", midnight=dbn_files.DAY))
    for col in x["tob"]:
        np.testing.assert_array_equal(x["tob"][col], y["tob"][col])
    assert y["gaps"] == 0


@pytest.mark.parametrize("kind", ["itch", "dbn"])
def test_damaged_files_are_refused_or_replayed_but_never_crash(tmp_path, kind):
    """A quick version of cpp/fuzz.cpp, which does the same under memory checks."""
    good, bad = str(tmp_path / "a.itch"), str(tmp_path / "bad")
    itch_random.stream(good, 400, 0)
    if kind == "dbn":
        dbn_files.convert(good, good := str(tmp_path / "a.dbn"))
    data, rng, refused = open(good, "rb").read(), np.random.default_rng(0), 0
    for _ in range(300):
        d = bytearray(data)
        for at in rng.integers(8, len(d), rng.integers(1, 5)):
            d[at] = rng.integers(256)
        open(bad, "wb").write(d[: rng.integers(len(d) // 2, len(d) + 1)])
        try:
            ql.replay(bad, config("TEST", midnight=dbn_files.DAY if kind == "dbn" else 0, sim_every=100_000, horizon=400_000, close=END))
        except RuntimeError:
            refused += 1
    assert refused > 0
