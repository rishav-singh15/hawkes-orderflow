"""Part 2: every engine against Python, no look into the future, and the pieces that the argument rests on. Made-up trades only."""
import numpy as np
import pytest
pytest.importorskip("jax"); pytest.importorskip("sklearn")           # pip install -e ".[part2]"
from hawkesflow import evaluate as ev, model as m
from hawkesflow.data import merge_bursts
from neuralflow import arena, classic, contenders, damped, engine, export, fake, neural, rivals
from neuralflow.learn import jax, jnp

SIZES = [0, 0, 60, 20, 10, 5, 2, 1, 1, 1]                          # how many bursts had 2, 3, 4, ... pieces
PICK = dict(damped=dict(powers=(19, 21, 23, 26), fast=18, ratios=True), net=dict(inputs="plain", H=8), trees=dict(inputs="damped"), gru=dict(D=8), neural=dict(D=8))

class Month:
    """Stands in for arena.Month: three made-up days."""
    def __init__(self, days, name="made-up"):
        self.symbol, self.name, self.gap_ms = "TEST", name, 0
        self.all = ["2026-01-01", "2026-01-02", "2026-01-03"]; self.learn, self.dates, self.kept = self.all[:2], self.all[1:], {}
        self.tapes = {d: (t, s.astype(np.int8), ev.imbalance(*ev.step_counts(t, s, 5.0)[:, 1:]).astype(np.float32)) for d, (_, _, t, s) in zip(self.all, days)}
    def tape(self, day): return self.tapes[day]
    def targets(self): return np.concatenate([self.tape(d)[2] for d in self.learn])
    def memories(self, dates, powers=(8, 11, 14, 17, 20, 23, 26)):
        s, out = np.zeros((2, len(powers))), {}
        for d in dates: day = ev.Day(d, *self.tape(d)[:2], 5.0, powers, s, np.zeros((2, 60))); s = day.s_end; out[d] = day.memory(powers)
        return out

@pytest.fixture(scope="module")
def month():
    days = fake.market(0.15, SIZES, seed=3, days=3)
    return Month([(a, b, np.round(t * 1e6) / 1e6, s) for a, b, t, s in days])          # whole microseconds, like the exchange

@pytest.fixture(scope="module")
def trained(month, tmp_path_factory):
    """Every family trained for a moment: its forecast for the third day in Python, and what the engines say."""
    learn, last = month.learn, month.dates[-1]; y = month.targets(); want, weights = {}, {}; stack = lambda X: np.vstack([X[d] for d in learn])
    for name, s in (("differences", dict(powers=(22, 26), fast=19, ratios=False)), ("damped", PICK["damped"])):
        X = {d: damped.features(Z, s["ratios"]) for d, Z in damped.memories(month, month.all, s["powers"], s["fast"]).items()}; w = ev.calibrate(stack(X), y); want[name], weights[name] = ev.apply(w, X[last]), w
    X = contenders.seen_by(month, "plain"); p, f = rivals.train_net(stack(X), y, H=8, passes=1); want["net"], weights["net"] = f(X[last]), export.net(p)
    X = contenders.seen_by(month, "damped"); p, f = rivals.train_trees(stack(X), y, leaves=8, trees=20); want["trees"], weights["trees"] = f(X[last]), export.trees(p)
    x = {d: np.log1p(ev.step_counts(*month.tape(d)[:2], 1.0).T).astype(np.float32) for d in month.all}
    p, f = rivals.train_gru(stack(x), np.concatenate([np.r_[month.tape(d)[2], np.float32(0)] for d in learn]), D=8, B=8, passes=1)
    want["gru"], weights["gru"] = f(np.vstack([x[month.all[1]][-rivals.WARM:], x[last]])[None])[0, :-1], export.gru(p)
    p = neural.train([month.tape(d) for d in learn], "forecast", D=8, passes=1, B=16); run = engine.Runner(p)
    want["neural"], weights["neural"] = [run.day(*month.tape(d)[:2]) @ p["read"] + p["read0"] for d in month.all][-1], engine.flat(p)
    (t0, s0, _), (t1, s1, _) = month.tape(month.all[1]), month.tape(last); warm = t0 > ev.DAY - 3600; tmp = tmp_path_factory.mktemp("part2")
    got = export.replay(export.program(PICK, tmp), {n: np.r_[0.0, w] for n, w in weights.items()}, np.r_[t0[warm] - ev.DAY, t1], np.r_[s0[warm], s1], tmp)
    return want, got, p

@pytest.mark.parametrize("name, near", [("differences", 1e-6), ("damped", 1e-6), ("net", 1e-5), ("trees", 2e-3), ("gru", 2e-5), ("neural", 2e-5)])
def test_every_engine_says_what_python_says(name, near, trained):
    difference = np.abs(trained[0][name] - trained[1][name])[720:]                    # the engine starts an hour before midnight: give it an hour to settle
    assert np.sqrt(np.mean(difference ** 2)) < near and len(difference) == 17_279 - 720

def test_python_and_the_library_agree_on_the_neural_hawkes_process(trained, month):
    """JAX trains the network, C++ runs it. The hidden state has to be the same after thousands of trades."""
    p = {k: jnp.asarray(v) for k, v in trained[2].items()}; t, side, _ = month.tape(month.all[0]); n = 5_000; t, side = t[:n], side[:n]
    step = lambda s, x: (lambda new: (new, new))(neural.trade(p, s, x)); dt = np.diff(t, prepend=0.0).astype(np.float32)
    _, every = jax.lax.scan(step, neural.empty(1, 8), (jnp.asarray(side[:, None], jnp.int32), jnp.asarray(dt[:, None])))
    grid = 5.0 * np.arange(1, int(t[-1] // 5)); last = np.searchsorted(t, grid, "right") - 1; seen = last >= 0; grid, last = grid[seen], last[seen]
    want = neural.fade([e[last, 0] for e in every], jnp.asarray((grid - t[last]).astype(np.float32)))
    got = engine.Runner(trained[2]).day(t, side)[:len(seen)][seen]
    assert np.abs(np.asarray(want) - got).max() < 2e-5

def test_the_likelihood_of_the_network_against_brute_force(trained, month):
    """Its integral is worked out on 16 points between two trades. Here it is added up in tiny steps instead."""
    p = trained[2]; t, side, _ = month.tape(month.all[0]); t, side = t[:300], side[:300]; q = {k: jnp.asarray(v) for k, v in p.items()}
    state, last, ll = neural.empty(1, 8), 0.0, 0.0
    for a, s in zip(t, side):
        grid = np.r_[0.0, np.geomspace(1e-7, a - last, 4_000)] if a - last > 1e-7 else np.array([0.0, a - last])
        rate = np.asarray(neural.intensity(q, neural.fade([x[0] for x in state], jnp.asarray(grid.astype(np.float32)))), float)
        ll += np.log(rate[-1, s]) - np.trapezoid(rate.sum(1), grid); state = neural.trade(q, state, (jnp.array([int(s)]), jnp.array([a - last], jnp.float32))); last = a
    assert engine.Runner(p).loglik(t, side) == pytest.approx(ll, abs=2e-2)

def test_the_network_expects_what_it_should_when_nothing_ever_changes():
    """With all weights at zero the rates are constant, so the expected counts are rate times five seconds."""
    p = {k: np.asarray(v) for k, v in neural.init(0, 8, 2.0).items()}; p["rates"] = 0 * p["rates"]; p["base"] = np.array([1.0, -0.5], np.float32)
    _, expected = engine.Runner(p).day(np.array([1.0]), np.array([0]), paths=400); rate = 2.0 * np.log1p(np.exp([1.0, -0.5]))
    assert np.allclose(expected.mean(0).reshape(2, 2), 5 * rate, rtol=2e-3)                         # both halves of the futures

@pytest.mark.parametrize("family, setting", [("damped", PICK["damped"]), ("net", dict(inputs="damped", H=8)), ("gru", dict(D=8, lr=0.01)), ("neural", dict(D=8, passes=1))])
def test_no_forecast_changes_when_the_future_does(family, setting, month, monkeypatch, tmp_path):
    """Replace all trades after 15:00 of the last day. Every forecast up to then has to stay as it was."""
    monkeypatch.setattr(contenders, "ROOT", tmp_path)                                                       # trained weights go there
    monkeypatch.setattr(rivals, "train_gru", (lambda f: lambda *a, **k: f(*a, **k, passes=1, B=8))(rivals.train_gru)); cut = 54_000.0; last = month.dates[-1]
    before = contenders.FAMILY[family](month, 0, **setting)[last]; t, side, y = month.tape(last); k = t <= cut; rng = np.random.default_rng(0)
    other = Month([(0, 0, *month.tape(d)[:2]) for d in month.all[:2]] + [(0, 0, np.r_[t[k], np.sort(rng.uniform(cut + 1e-3, ev.DAY, 50_000))], np.r_[side[k], rng.integers(0, 2, 50_000)])], "another future")
    after = contenders.FAMILY[family](other, 0, **setting)[last]; step = int(cut // 5)                       # forecast number i is made at (i + 1) * 5 s
    assert np.array_equal(before[:step], after[:step]) and not np.array_equal(before[step:], after[step:])

def test_a_damped_memory_cannot_grow_without_limit():
    """However fast one side trades, at most 1.32 a second gets in: ln(2) over the half-life of 0.52 s. The chip relies on it."""
    t = np.sort(np.random.default_rng(0).uniform(0, 600, 3_000_000)); grid = np.array([600.0])                   # 5,000 buys a second for ten minutes
    Z, _, _ = damped.states(t, np.zeros(len(t), np.int64), grid, m.betas_for((22, 26)), m.betas_for((19,))[0], np.zeros((2, 2)), np.zeros(2))
    most = np.log(2) / 2 ** 19 * 1e6 * 2.0 ** np.array([22, 26]) * 1e-6 / np.log(2)
    assert np.all(Z[0, 0] < most + 1) and most[1] < 129 and Z[0, 0, 1] > 100

def test_training_on_the_forecast_never_does_worse_where_it_was_trained(month):
    """Same model, same data, other goal: on the training day its squared error has to be at most that of the likelihood's answer."""
    powers = (10, 14, 18, 22, 26); t, side, y = month.tape(month.all[0]); day = ev.Day("", t, side.astype(np.int64), 5.0, powers, np.zeros((2, 5)), np.zeros((2, 60))); X = np.hstack(day.memory(powers))
    p = m.fit(t, side.astype(np.int64), ev.DAY, m.betas_for(powers)); q = classic.fit_forecast(X, day.y, powers, p["A"], len(t) / 2 / ev.DAY)
    mse = lambda w: np.mean((day.y - ev.apply(ev.calibrate(classic.signal(w, X), day.y), classic.signal(w, X))) ** 2)
    assert mse(q) < mse(p) and m.branching_ratio(q["A"]) < 1

def test_cutting_decisions_into_pieces():
    rng = np.random.default_rng(0); t = np.arange(1, 20_001, dtype=float); side = rng.integers(0, 2, len(t)); T, S = fake.cut(t, side, 0.3, SIZES, 1.0, rng); n = np.diff(np.r_[np.searchsorted(T, t), len(T)])
    assert np.isin(t, T).all() and (n == 1).mean() == pytest.approx(0.7, abs=0.02) and n.max() == 9 and np.array_equal(np.repeat(side, n), S)
    assert len(merge_bursts(50)(T, S)[0]) == len(t)                              # counting bursts once finds the decisions again

def test_the_formula_for_the_flip():
    """report/why.md: with 3.15 trades a second and pieces 1 ms apart, the short memory wins from 5.6% pieces on."""
    share = np.linspace(0, 0.2, 2001); assert share[np.argmax(fake.gain_of_a_fast_memory(share, 3.15) > 0.09)] == pytest.approx(0.056, abs=0.0005)

def test_february_needs_these_days_and_each_of_them_once(monkeypatch):
    """The locked test of Part 2 learns from December and January. Every day is fetched before several workers start."""
    asked = []; monkeypatch.setattr(arena, "load_day", lambda symbol, day, unlock: asked.append(day)); arena.fetch(("BTCUSDT", ("2027-02",), False))
    m = arena.Month("BTCUSDT", "2027-02"); assert asked == m.all and (asked[0], asked[-1], len(asked)) == ("2026-12-01", "2027-02-28", 90)
    assert (m.learn[0], m.learn[-1], m.dates[arena.PAST], m.dates[-1]) == ("2026-12-01", "2027-01-31", "2027-02-01", "2027-02-28")
    assert 1 <= arena.workers() <= 4                                 # asks this computer for its memory, so a surprise shows up now and not in March
