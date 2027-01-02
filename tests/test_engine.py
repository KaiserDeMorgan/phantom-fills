import numpy as np
import pytest

import queuelab as ql
from itch_random import stream


def config(symbol, **kw):
    c = ql.Config()
    c.symbol = symbol
    for k, v in kw.items():
        setattr(c, k, v)
    return c


@pytest.fixture(scope="module")
def tape(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("t") / "synth.itch")
    s = ql.Synth()
    s.limit, s.market, s.c0 = 40, 12, 1.4
    ql.write_tape(path, s, 1200, 3)
    return path


@pytest.mark.parametrize("seed", range(20))
def test_best_prices_match_a_slow_obvious_book(tmp_path, seed):
    path = str(tmp_path / "r.itch")
    want = np.array(stream(path, 1500, seed))
    rep = ql.replay(path, config("TEST"))
    got = np.column_stack([rep["tob"][k] for k in ("t", "bid", "ask", "bsz", "asz")])
    np.testing.assert_array_equal(got, want)
    assert rep["left_on_book"] == 0
    assert rep["front_hits"] == rep["executions"] > 0


def test_a_simulated_order_never_beats_the_real_order_in_front(tape):
    rep = ql.replay(tape, config("SYNT", sim_every=ql.SEC, horizon=5 * ql.SEC))
    lives, sims = rep["lives"], rep["sims"]
    buy = lives["buy"] & (lives["shares"] == 100)
    for t0, t1, end in zip(*(sims[k][sims["buy"]] for k in ("t0", "t1", "end"))):
        if end != ord("f"):
            continue
        ahead = buy & (lives["t0"] < t0) & (lives["t1"] >= t0)
        assert lives["t1"][ahead].max() <= t1  # everyone ahead had traded or left


def test_same_input_same_output(tape):
    a, b = (ql.replay(tape, config("SYNT", sim_every=ql.SEC, snap_every=ql.SEC)) for _ in range(2))
    for table in ("tob", "lives", "snaps", "sims"):
        for k in a[table]:
            np.testing.assert_array_equal(a[table][k], b[table][k])


def policy(flag, delay):
    p = ql.Policy()
    p.ahead_edges, p.signal_edges, p.table, p.delay = [], [], [flag], delay
    return p


def test_cancel_delay_is_respected(tape):
    def fills(p):
        s = ql.replay(tape, config("SYNT", sim_every=ql.SEC, horizon=2 * ql.SEC, policy=p))["sims"]
        return (s["end"][s["buy"]] == ord("f")).sum()

    never = fills(policy(0, 0))
    by_delay = [fills(policy(1, d)) for d in (0, ql.SEC // 4, ql.SEC // 2, ql.SEC, 3 * ql.SEC)]
    assert by_delay[0] == 0 and by_delay == sorted(by_delay) and by_delay[-1] == never > 0


def test_torn_file_is_an_error(tape, tmp_path):
    cut = tmp_path / "cut.itch"
    cut.write_bytes(open(tape, "rb").read()[:-5])
    with pytest.raises(RuntimeError, match="truncated"):
        ql.replay(str(cut), config("SYNT"))


def test_profit_after_a_fill_uses_the_last_quote_before_the_mark():
    from queuelab.markout import profit_after
    tob = {"t": np.array([0, 10, 20]), "bid": np.array([100, 102, 90]), "ask": np.array([104, 106, 94])}
    sims = {"t1": np.array([5, 5, 15]), "px": np.array([100, 104, 102]), "buy": np.array([True, False, True]),
            "end": np.frombuffer(b"ffh", np.int8)}
    # Marks at 14 use the quote from 10 (mid 104): buy at 100 earns 4, sell at 104 earns 0. The third never filled.
    np.testing.assert_allclose(profit_after(sims, tob, 9), [4, 0, 0])


def test_duckdb_agrees_with_numpy(tape, tmp_path):
    from queuelab.markout import profit_after
    from queuelab.store import profit_by_day, save
    rep = dict(ql.replay(tape, config("SYNT", sim_every=ql.SEC, horizon=ql.SEC // 2)))
    last = np.r_[np.diff(rep["tob"]["t"]) > 0, True]  # one quote per timestamp, so the join has one answer
    rep["tob"] = {k: v[last] for k, v in rep["tob"].items()}
    save(rep, tmp_path, "2026-01-05", "SYNT")
    save(rep, tmp_path, "2026-01-06", "SYNT")
    got = profit_by_day(tmp_path, 10**8)
    want = profit_after(rep["sims"], rep["tob"], 10**8).mean()
    assert len(got) == 2
    np.testing.assert_allclose(got["profit"], want, atol=1e-9)
