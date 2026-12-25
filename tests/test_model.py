"""The maths, checked on simulated data where the right answer is known. No market data needed."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import kstest
from hawkesflow import data, model as m

K = len(m.BETAS)
MU = np.array([0.6, 0.5])
A = np.array([[.20, .10, .10, .10, .10, .02, .02, .03, .03, .05],
              [.02, .02, .03, .03, .05, .18, .12, .10, .10, .10]])
P = dict(mu=MU, A=A, betas=m.BETAS)
ZERO = np.zeros((2, K))

@pytest.fixture(scope="module")
def sim():
    return m.simulate(MU, A, m.BETAS, 40_000.0, 1, ZERO)

def test_simulated_rate_matches_theory(sim):
    want = np.linalg.solve(np.eye(2) - m.branching_matrix(A), MU)
    assert np.allclose(np.bincount(sim[1]) / 40_000, want, rtol=0.05)

def test_fit_recovers_known_parameters(sim):
    p = m.fit(*sim, 40_000.0)
    assert np.allclose(m.branching_matrix(p["A"]), m.branching_matrix(A), atol=0.06)
    assert np.allclose(p["mu"], MU, atol=0.12)

def test_fit_reaches_the_top():
    """At the best point the slope is zero for every weight above zero, and not positive for weights at zero.
    These are the random trades on which the library optimiser used to stop early."""
    rng = np.random.default_rng(1); T = 20_000.0; n = rng.poisson(8 * T)
    t = np.sort(rng.uniform(0, T, n)); s = rng.integers(0, 2, n)
    X, comp = m.exposure(t, s, T, m.BETAS, ZERO)
    for i in (0, 1):
        th, _ = m.fit_side(X, s == i, T, comp)
        R = np.column_stack([np.ones((s == i).sum()), X[s == i]]); cost = np.r_[T, comp]
        slope = ((R / (R @ th)[:, None]).sum(0) - cost) / cost
        assert np.abs(slope[th > 1e-9]).max() < 1e-5 and slope.max() < 1e-5

@pytest.mark.parametrize("target", [0.0, 0.95])
def test_fit_at_the_edges(target):
    """No self-excitation at all, and a process close to blowing up."""
    A2 = A * target / m.branching_ratio(A)
    t, s = m.simulate(MU, A2, m.BETAS, 40_000.0, 2, ZERO)
    assert abs(m.branching_ratio(m.fit(t, s, 40_000.0)["A"]) - target) < 0.05

def test_time_rescaling_accepts_the_true_model(sim):
    for i in (0, 1):
        assert kstest(m.rescaled_gaps(P, *sim, i), "expon").statistic < 0.01

def test_forecast_formula_matches_simulation(sim):
    X, _ = m.event_states(*sim, m.BETAS, ZERO)
    x = X[5000]; c, W = m.forecast_weights(P, 5.0)
    n = np.array([np.bincount(m.simulate(MU, A, m.BETAS, 5.0, r, x.reshape(2, K))[1].astype(int), minlength=2)
                  for r in range(20_000)])
    assert np.all(np.abs(n.mean(0) - (c + W @ x)) < 5 * n.std(0) / np.sqrt(len(n)))

def test_likelihood_does_not_care_where_a_window_is_cut(sim):
    """This is the bug from the college version: cut the day in two, and nothing may change."""
    t, s = sim; T, mid = 40_000.0, 15_000.0; cut = t <= mid
    at_mid = m.states_at(t, s, np.array([mid]), m.BETAS, ZERO)[0].reshape(2, K)
    whole = m.loglik(P, t, s, T, ZERO)
    parts = m.loglik(P, t[cut], s[cut], mid, ZERO) + m.loglik(P, t[~cut] - mid, s[~cut], T - mid, at_mid)
    assert np.isclose(whole, parts, rtol=1e-10)

def test_window_refits_match_a_plain_fit(sim):
    """One window over all the data must give the same answer as fit()."""
    t, s = sim
    p, q = m.fit(t, s, 40_000.0), m.fit_windows(t, s, m.BETAS, ZERO, [40_000.0], 40_000.0)[0]
    assert np.allclose(m.branching_matrix(p["A"]), m.branching_matrix(q["A"]), atol=1e-3)

def test_order_splitting_is_merged():
    ts = np.array([10**15, 10**15, 10**15 + 5, 10**15 + 5])
    raw = pd.DataFrame(dict(agg_id=range(4), ts=ts, qty=[1., 2., 3., 4.], buyer_is_maker=[False, False, False, True]))
    out = data.clean(raw)
    assert out["side"].tolist() == [0, 0, 1] and out["qty"].tolist() == [3., 3., 4.] and out["rows"].tolist() == [2, 1, 1]

@pytest.mark.parametrize("damage", ["split orders", "100 ms stamps"])
def test_bad_timestamps_fake_self_excitation(damage):
    """Pure random trades have a branching ratio of 0. Two common kinds of data damage make it look large."""
    rng = np.random.default_rng(0); T = 20_000.0; n = rng.poisson(8 * T)
    t = np.sort(rng.uniform(0, T, n)); s = rng.integers(0, 2, n)
    assert m.branching_ratio(m.fit(t, s, T)["A"]) < 0.1              # not exactly 0: a slow memory looks a bit like a base rate
    if damage == "split orders":
        pieces = rng.geometric(0.5, n); t, s = np.repeat(t, pieces), np.repeat(s, pieces)
    else:
        t = np.floor(t * 10) / 10
    assert m.branching_ratio(m.fit(t, s, T)["A"]) > 0.3

def test_locked_days_are_refused():
    for call in (data.guard, lambda d: data.load_day("BTCUSDT", d), lambda d: data.read_raw("BTCUSDT", d)):
        with pytest.raises(PermissionError):
            call("2026-10-15")
