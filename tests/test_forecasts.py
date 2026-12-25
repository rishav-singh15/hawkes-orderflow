"""Leakage checks. Every model is run on simulated days, and none may see past the moment it forecasts at."""
import numpy as np
import pytest
from hawkesflow import evaluate as ev, forecasters as fc, model as m

G = m.HALF_LIVES
POWERS = tuple(sorted({*G, *(p for g in fc.LADDER.values() for p in g)}))
MU = np.array([0.6, 0.5])
A = np.array([[.20, .10, .10, .10, .10, .02, .02, .03, .03, .05],
              [.02, .02, .03, .03, .05, .18, .12, .10, .10, .10]])
MODELS = {"B1": fc.b1, "B2": fc.b2(20), "B3": fc.b3(3), "B4": fc.b4(G), "H1": fc.hawkes("H1", (22,)), "H2": fc.hawkes("H2", G), "H3": fc.hawkes_hourly("H3", G)}

def make_days(events, hawkes=None):
    """Three days in a row, with the memory and the Hawkes fits carried along as in evaluate.walk."""
    hawkes = hawkes or {"H1": (22,), "H2": G}; at = lambda g: [POWERS.index(p) for p in g]
    s, before, out = np.zeros((2, len(POWERS))), np.zeros((2, 60)), []
    for n, (t, side) in enumerate(events):
        d = ev.Day(n, t, side, 5.0, POWERS, s, before)
        d.fits = {name: m.fit(t, side, ev.DAY, m.betas_for(g), s[:, at(g)]) for name, g in hawkes.items()}
        if n and "H2" in hawkes:
            t0, side0 = events[n - 1]
            d.fits["H3"] = m.fit_windows(np.r_[t0, t + ev.DAY], np.r_[side0, side], m.BETAS, out[-1].s0[:, at(G)],
                                         ev.DAY + 3600.0 * np.arange(24), 4 * 3600.0)
        out.append(d); s, before = d.s_end, d.steps[:, -60:]
    return out

def forecasts(days, model):
    f = np.empty(len(days[-1].y))
    for steps, signal, _ in model(days[:-1], days[-1]):
        f[steps] = signal(days[-1])[steps]
    return f

@pytest.fixture(scope="module")
def events():
    return [m.simulate(MU, A, m.BETAS, ev.DAY, seed, np.zeros((2, 5))) for seed in (1, 2, 3)]

@pytest.fixture(scope="module")
def days(events):
    return make_days(events)

@pytest.fixture(scope="module")
def changed_after_noon(events):
    """The same days, except that everything after noon on the last one is flipped from buy to sell and back."""
    t, side = events[2]
    return make_days([*events[:2], (t, np.where(t > 43_200, 1 - side, side))])

@pytest.mark.parametrize("name", MODELS)
def test_no_model_sees_the_future(name, days, changed_after_noon):
    a, b = forecasts(days, MODELS[name]), forecasts(changed_after_noon, MODELS[name])
    noon = 43_200 // 5                                              # forecast i is made at time 5 * (i + 1)
    assert np.array_equal(a[:noon], b[:noon]) and not np.allclose(a[noon:], b[noon:])

@pytest.mark.parametrize("name", MODELS)
def test_swapping_buys_and_sells_flips_every_forecast(name, days, events):
    mirrored = make_days([(t, 1 - side) for t, side in events])
    f, g = forecasts(days, MODELS[name]), forecasts(mirrored, MODELS[name])
    assert np.allclose(f, -g, atol=2e-3)

def test_shuffled_target_scores_zero_and_a_peek_scores_high(days):
    rng = np.random.default_rng(0)
    real = [d.y for d in days]
    try:
        for d in days: d.y = rng.permutation(d.y)
        assert abs(score(days, MODELS["B4"])) < 0.003
    finally:
        for d, y in zip(days, real): d.y = y
    peek = lambda past, today: [(fc.ALL, lambda d: ev.imbalance(*d.steps[:, 1:]), None)]      # looks at the answer
    assert score(days, peek) > 0.99

def score(days, model):
    r = ev.rolling(iter(days), {"it": model}, 1, 1)["it"]
    return ev.r2(r["loss"], r["loss0"])

def test_steps_match_a_slow_count(days, events):
    t, side = events[2]; d = days[2]
    for i in (0, 1, 777, len(d.y) - 1):
        now = 5.0 * (i + 1)
        buys, sells = [((t > now) & (t <= now + 5) & (side == j)).sum() for j in (0, 1)]
        assert d.y[i] == (buys - sells) / max(buys + sells, 1)
        old = t[(t <= now) & (side == 1)]
        assert np.isclose(d.memory([20])[1, i, 0], (2.0 ** (-(now - old) / (2**20 * 1e-6))).sum() + d.s0[1, POWERS.index(20)] / m.betas_for(20) * 2.0 ** (-now / (2**20 * 1e-6)))

def test_bootstrap_finds_a_real_gap_and_not_a_fake_one():
    rng = np.random.default_rng(1); base = rng.uniform(4000, 5000, 60)
    noisy = lambda level: base * level + rng.normal(0, 5, 60)
    _, (lo, hi), p = ev.bootstrap_r2_gap(noisy(0.90), noisy(0.92), base)
    assert lo > 0.015 and hi < 0.025 and p < 0.001
    _, (lo, hi), p = ev.bootstrap_r2_gap(noisy(0.90), noisy(0.90), base)
    assert lo < 0 < hi and p > 0.05
