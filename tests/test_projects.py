"""Each project must recover an answer that is known in advance."""
import itertools

import numpy as np
import pytest

import queuelab as ql
from queuelab import correction as co, hazards as hz, identify as idn, stopping as st
from test_engine import config

EDGES = list(np.r_[50, np.arange(150, 6000, 100)].astype(float))
SECONDS, SEED = 21_600, 5


def market(tmp_path_factory, gamma, slope):
    s = ql.Synth()
    s.limit, s.market, s.c0, s.gamma, s.slope = 40, 12, 1.4, gamma, slope
    path = str(tmp_path_factory.mktemp("m") / "m.itch")
    ql.write_tape(path, s, SECONDS, SEED)
    rep = ql.replay(path, config("SYNT", count_edges=EDGES, snap_every=ql.SEC // 5))
    lm = hz.landmarks(rep)
    return s, path, rep, lm[lm["queue"] < 100_000]


@pytest.fixture(scope="module")
def even(tmp_path_factory):
    return market(tmp_path_factory, gamma=-0.7, slope=0.0)


@pytest.fixture(scope="module")
def back_heavy(tmp_path_factory):
    return market(tmp_path_factory, gamma=-0.7, slope=2.0)


def simulate(path, rates, gamma, lots, horizon):
    c = config("SYNT", sim_every=ql.SEC, horizon=int(horizon * ql.SEC), sim_shares=100 * lots, rates=rates, gamma=gamma)
    return ql.replay(path, c)["sims"]


# Who cancels, and from where
def test_place_effect_is_recovered(even, back_heavy):
    for (_, _, _, lm), true in ((even, 0.0), (back_heavy, 2.0)):
        m = hz.cancel_model(lm, window=0.02)
        assert abs(m.params["place"] - true) < 4 * m.bse["place"]
        assert abs(m.params["log_queue"] + 0.7) < 6 * m.bse["log_queue"]


# How others react, and what it does to fills
def test_reaction_exponents_are_recovered(even):
    _, gamma, se = co.fit_rates(even[2], EDGES)
    for k, true in (("cancel", -0.7), ("market", 0.0), ("limit", 0.0)):
        assert abs(gamma[k] - true) < 4 * se[k]


@pytest.mark.parametrize("lots,horizon", [(1, 0.9), (4, 1.1)])
def test_reweighting_recovers_the_counterfactual(even, lots, horizon):
    synth, path, rep, _ = even
    rates, gamma, _ = co.fit_rates(rep, EDGES)
    g = co.reaction(gamma)
    sims = simulate(path, rates, g, lots, horizon)
    est = co.estimates(sims, g, block_seconds=60)
    seen, unseen = (np.mean(ql.truth(synth, SECONDS, SEED, 1.0, horizon, lots, v, 20)) for v in (True, False))
    assert abs(est.estimate["replay"] - unseen) < 0.01     # replay answers the wrong question correctly
    assert est.estimate["replay"] - seen > 0.01            # and is too optimistic about the right one
    assert abs(est.estimate["reweighted"] - seen) < 0.01   # reweighting answers the right one
    assert co.diagnose(sims, 60).abs().max() < 3.5


def test_diagnostic_catches_a_missing_place_effect(back_heavy):
    _, path, rep, lm = back_heavy
    slope = float(hz.cancel_model(lm, 0.02).params["place"])
    t = {}
    for used in (0.0, slope):
        rates, gamma, _ = co.fit_rates(rep, EDGES, place_slope=used)
        t[used] = co.diagnose(simulate(path, rates, co.reaction(gamma), 1, 0.9), 60)["s_cancel_ahead"]
    assert abs(t[0.0]) > 10 and abs(t[slope]) < 3.5


def replayed(path, synth, seed=100, **kw):
    ql.write_tape(path, synth, SECONDS, seed)
    return ql.replay(path, config("SYNT", count_edges=EDGES, **kw))


def synthetic(**kw):
    s = ql.Synth()
    s.limit, s.market, s.lag = 40, 12, 0.002
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_arrivals_reveal_a_reaction_that_a_slope_gets_wrong(tmp_path):
    """Nobody reacts here. Busy spells shorten queues and raise cancelling, so the slope claims they do."""
    rep = replayed(str(tmp_path / "a.itch"), synthetic(c0=0.6, gamma=0.0, busy=3.0))
    _, slope, _ = co.fit_rates(rep, EDGES)
    seen = idn.reaction(rep, 0.02, skip=0.002)
    assert slope["cancel"] < -0.3
    assert abs(seen.exponent["reaction"]) < 4 * seen.se["reaction"]
    assert abs(seen.exponent["placebo"]) < 4 * seen.se["placebo"]


def test_arrivals_recover_a_real_reaction(tmp_path):
    seen = idn.reaction(replayed(str(tmp_path / "a.itch"), synthetic(c0=1.3)), 0.02, skip=0.002)
    assert abs(seen.exponent["reaction"] + 0.7) < 4 * seen.se["reaction"]
    assert seen.exponent["reaction"] < -4 * seen.se["reaction"]


@pytest.mark.parametrize("change", [dict(c0=1.3), dict(c0=0.75, busy=3.0), dict(c0=0.95, gamma=0.7), dict(c0=1.19, slope=2.0)])
def test_thinning_recovers_the_counterfactual_without_a_baseline_rate(tmp_path, change):
    synth, path, lots, horizon = synthetic(**change), str(tmp_path / "a.itch"), 4, 1.1
    ql.write_tape(path, synth, SECONDS, 100)
    c = config("SYNT", sim_every=ql.SEC, horizon=int(horizon * ql.SEC), sim_shares=100 * lots,
               thin=True, gamma=co.reaction({"cancel": synth.gamma}))
    rates = ql.Rates()
    rates.place_slope = synth.slope
    c.rates = rates
    s = ql.replay(path, c)["sims"]
    live = s["px"] == 500_000
    want = np.mean(ql.truth(synth, SECONDS, 100, 1.0, horizon, lots, True, 20))
    assert abs(np.mean(s["end"][live] == ord("f")) - want) < 0.012


def test_thinning_with_no_reaction_is_plain_replay(tmp_path):
    path = str(tmp_path / "a.itch")
    ql.write_tape(path, synthetic(c0=1.3), 3_000, 1)
    end = [np.sort(ql.replay(path, config("SYNT", sim_every=ql.SEC, horizon=ql.SEC, sim_shares=300, thin=t))["sims"]["t1"]) for t in (False, True)]
    np.testing.assert_array_equal(*end)


def test_mismatched_activity_cells_are_an_error(tmp_path):
    path = str(tmp_path / "a.itch")
    ql.write_tape(path, synthetic(), 100, 1)
    rates = ql.Rates()
    rates.pace = [1.0, 2.0]
    with pytest.raises(RuntimeError, match="pace"):
        ql.replay(path, config("SYNT", rates=rates))


# The follow-up: when to cancel
def cancel_model(ahead, life):
    fill = np.array([3.0, 1.5, 0.8])
    switch = np.array([[-1, 1, 0], [0.5, -1, 0.5], [0, 1, -1]]) / life
    advance = np.array([fill + 0.25 * a for a in range(ahead + 1)])
    return st.Model(ahead, advance, fill, np.array([0.5, 0.05, 0.01]), np.array([0.01, 0.05, 0.4]), switch,
                    np.array([-0.4, 0.7, 1.1]), -1.0)


@pytest.mark.parametrize("delay", [0.0, 0.05, 0.5])
def test_solver_matches_brute_force(delay):
    m = cancel_model(2, 0.3)
    v, _ = st.solve(m, delay)
    every = [st.policy_value(m, delay, np.array(b, bool)) for b in itertools.product((0, 1), repeat=9)]
    np.testing.assert_allclose(v, np.max(every, axis=0), atol=1e-12)


def test_delay_never_helps():
    m = cancel_model(8, 1.0)
    values = [st.solve(m, d)[0] for d in (0, 1e-3, 1e-2, 0.1, 1.0)]
    assert all((a >= b - 1e-12).all() for a, b in zip(values, values[1:]))
