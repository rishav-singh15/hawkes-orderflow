"""Every contender of Part 2 behind one door:   signals(family, month, seed, **setting) -> {date: signals}

Six settings per family, the cheapest first. research/experiments/13_settings.py picks one of them on September, by the rule of Part 1."""
from datetime import date, timedelta
import numpy as np
from hawkesflow.data import ROOT
from hawkesflow.evaluate import step_counts
from . import damped, engine, neural, rivals

SETTINGS = dict(
    damped=[dict(powers=(22, 26), fast=19, ratios=False), dict(powers=(18, 22, 26), fast=19, ratios=False), dict(powers=(22, 26), fast=18, ratios=True),
            dict(powers=(18, 22, 26), fast=18, ratios=True), dict(powers=(19, 21, 23, 26), fast=18, ratios=True), dict(powers=(18, 20, 22, 24, 26), fast=18, ratios=True)],
    net=[dict(inputs=i, H=H) for H in (8, 16, 32) for i in ("plain", "damped")],
    trees=[dict(inputs=i, leaves=l, trees=n) for l, n in ((8, 200), (16, 200), (16, 600)) for i in ("plain", "damped")],
    gru=[dict(D=D, lr=lr) for D in (8, 16, 32) for lr in (0.003, 0.01)],
    neural=[dict(D=D, passes=p) for D in (8, 16, 32) for p in (3, 6)])

def damped_line(m, seed, powers, fast, ratios):
    return {d: damped.features(Z, ratios) for d, Z in damped.memories(m, m.dates, powers, fast).items()}

def seen_by(m, inputs):
    """What the small network and the trees see, for every day of the month's data: imbalances, and how much was going on.
    plain: the seven memories of Part 1.   damped: four of the new ones."""
    if inputs not in m.kept:
        Z = m.memories(m.all) if inputs == "plain" else damped.memories(m, m.all, (19, 21, 23, 26), 18)
        m.kept[inputs] = {d: rivals.features(z) for d, z in Z.items()}
    return m.kept[inputs]

def net(m, seed, inputs, H):
    X = seen_by(m, inputs); _, f = rivals.train_net(np.vstack([X[d] for d in m.learn]), m.targets(), H=H, seed=seed); return {d: f(X[d]) for d in m.dates}

def trees(m, seed, inputs, leaves, trees):
    X = seen_by(m, inputs); _, f = rivals.train_trees(np.vstack([X[d] for d in m.learn]), m.targets(), leaves, trees, seed=seed); return {d: f(X[d]) for d in m.dates}

def gru(m, seed, D, lr):
    seconds = lambda d: np.log1p(step_counts(*m.tape(d)[:2], 1.0).T).astype(np.float32)                        # log of 1 + buys and 1 + sells, 86,400 x 2
    y = np.concatenate([np.r_[m.tape(d)[2], np.float32(0)] for d in m.learn])                                  # the forecast made at midnight has no target
    _, f = rivals.train_gru(np.vstack([seconds(d) for d in m.learn]), y, D=D, lr=lr, seed=seed)
    before = lambda d: (date.fromisoformat(d) - timedelta(1)).isoformat()
    return {d: f(np.vstack([seconds(before(d))[-rivals.WARM:], seconds(d)])[None])[0, :-1] for d in m.dates}

def network(m, goal, seed, D, passes):
    """A neural Hawkes process trained on the month's learning days. Its weights are kept under data/signals."""
    path = ROOT / "data/signals" / f"{m.symbol}-{m.name}-{m.gap_ms}ms-weights-{goal}-D{D}-passes{passes}-seed{seed}.npz"
    if not path.exists(): path.parent.mkdir(parents=True, exist_ok=True); np.savez(path, **neural.train([m.tape(d) for d in m.learn], goal, D=D, passes=passes, seed=seed))
    return dict(np.load(path))

def neural_forecast(m, seed, D, passes):
    p = network(m, "forecast", seed, D, passes); run = engine.Runner(p); return {d: run.day(*m.tape(d)[:2]) @ p["read"] + p["read0"] for d in m.dates}

def neural_likelihood(m, seed, D, passes, paths=32):
    """The same network, trained on the likelihood. Per step: the buys and sells that it expects itself, twice, from two halves of the futures, then its hidden
    state. The first row of each day, in place of a step at second 0, holds the log-likelihood of that day per trade."""
    p = network(m, "likelihood", seed, D, passes); run, judge, out = engine.Runner(p), engine.Runner(p), {}
    for i, d in enumerate(m.dates):
        t, side, _ = m.tape(d); state, expected = run.day(t, side, paths, seed=i); top = np.zeros((1, 4 + D)); top[0, 0] = judge.loglik(t, side) / len(t)
        out[d] = np.vstack([top, np.hstack([expected, state])]).astype(np.float32)
    return out

FAMILY = dict(damped=damped_line, net=net, trees=trees, gru=gru, neural=neural_forecast, neural_likelihood=neural_likelihood)

def signals(family, m, seed=0, **setting):
    """Trains and forecasts, or reads the answer from data/signals if this has been done before."""
    name = "-".join([m.symbol, m.name, f"{m.gap_ms}ms", family, *(f"{k}{v}" for k, v in setting.items()), f"seed{seed}"]).replace(" ", "")
    path = ROOT / "data/signals" / f"{name}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True); np.savez(path, **{d: np.asarray(x, np.float32) for d, x in FAMILY[family](m, seed, **setting).items()})
    return {d: x.astype(float) for d, x in np.load(path).items()}
