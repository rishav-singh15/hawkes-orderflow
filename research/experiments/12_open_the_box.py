"""What do the networks know that the regression does not? August only, with networks that learned from July.

python research/experiments/12_open_the_box.py          about fifteen minutes on two cores

1. How well do four networks do?
2. One straight line after the other, each with one idea more: how a trade counts, and whether the line sees the ratio (buys - sells) /
   (buys + sells) of each memory, the plain difference, or both. All lines are refitted every day on the last seven days.
3. Ask the neural Hawkes process directly: at random moments, slip in a burst of n trades on one side, and see how far the forecast moves.
4. Is 1 / (1 + r) the right weight? Sort the trades by r, give every group its own memory, and let the line say what a trade of each group is worth.
5. A Hawkes model has an answer of its own: the chance that a trade is new, and no echo of the trades just before it. How good is that weight?"""
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numba import njit
from scipy.signal import lfilter
from hawkesflow import evaluate as ev, runlog
from hawkesflow.model import betas_for, fit
from neuralflow import contenders, damped, engine, neural
from neuralflow.arena import Month, known

COINS, POWERS, FAST = ("BTCUSDT", "ETHUSDT"), (19, 21, 23, 26), 18
NETWORKS = dict(net=dict(inputs="plain", H=16), trees=dict(inputs="plain", leaves=16, trees=200), gru=dict(D=16, lr=0.01)); NEURAL = dict(D=16, passes=3)
BURSTS, MOMENTS = (1, 2, 3, 5, 10, 20, 50, 100), 2_000
EDGES, TWO = np.array([0.5, 1.5, 3.5, 7.5, 15.5, 40.0]), (22, 26)          # groups of r, and two memories (4 s and 67 s) for question 4

def log_per_second(m):
    """Every second adds the logarithm of 1 + its trades, which then fades with the same half-lives."""
    rest, out = np.zeros((len(POWERS), 2, 1)), {}
    for d in m.dates:
        c = np.log1p(ev.step_counts(*m.tape(d)[:2], 1.0).astype(float)); Z = []
        for k, p in enumerate(POWERS):
            y, rest[k] = lfilter([1.0], [1.0, -0.5 ** (1e6 / 2.0 ** p)], c, axis=1, zi=rest[k]); Z.append(y[:, 4:-1:5])      # at 5 s, 10 s, ...
        out[d] = np.stack(Z, 2)
    return out

def ask(m, p, plain, softer):
    """How far do n trades within n milliseconds move each forecast? Average over random moments of the last day, as a move towards their side."""
    last, before = m.dates[-1], m.dates[-8:-1]; t, side, _ = m.tape(last); rng = np.random.default_rng(0); when = np.sort(rng.uniform(3600, 86_000, MOMENTS)); y = np.concatenate([m.tape(d)[2] for d in before]).astype(float)
    lines = {"every trade": (plain, lambda x: ev.imbalance(*x), lambda n, r: n), "bursts once": (m.once, lambda x: ev.imbalance(*x), lambda n, r: 1), "damped": (softer, lambda x: damped.features(x), lambda n, r: sum(1 / (1 + r + i) for i in range(n)))}
    fast, slow = betas_for((FAST,))[0], betas_for(POWERS); moved = {}
    for name, (Z, see, weight) in lines.items():
        w = ev.calibrate(np.vstack([see(Z[d]) for d in before]), y); at = Z[last][:, (when // 5).astype(int) - 1]                        # the memories at the last full step
        r = np.array([[np.exp(-fast * (a - t[(side == s) & (t <= a) & (t > a - 5)])).sum() for a in when] for s in (0, 1)]) if name == "damped" else np.zeros((2, MOMENTS))
        moved[name] = [np.mean([(1 - 2 * s) * (ev.apply(w, see(at + np.array([weight(n, x) for x in r[s]])[None, :, None] * np.eye(2)[s][:, None, None])) - ev.apply(w, see(at))) for s in (0, 1)]) for n in BURSTS]
    run, i, out = engine.Runner(p), 0, np.zeros((2, len(BURSTS), MOMENTS)); f = lambda h: float(h[0] @ p["read"] + p["read0"])
    for j, a in enumerate(when):
        k = np.searchsorted(t, a, "right"); run.feed(t[i:k], side[i:k], []); i = k
        for s in (0, 1):
            for b, n in enumerate(BURSTS):
                end = a + (n + 1) * 1e-3; out[s, b, j] = (1 - 2 * s) * (f(run.copy().feed(a + 1e-3 * np.arange(1, n + 1), np.full(n, s), [end])) - f(run.copy().feed([], [], [end])))
    return moved | {"neural Hawkes": out.mean((0, 2)).tolist()}

@njit
def sorted_by_r(t, side, grid, betas, fast, z, r, count, total):
    """One memory per side, group of r and half-life. No weights: every trade adds 1 to the memory of its group."""
    out, last, i = np.empty((len(grid),) + z.shape), 0.0, 0
    for g in range(len(grid)):
        while i < len(t) and t[i] <= grid[g]:
            r *= np.exp(-fast * (t[i] - last)); z *= np.exp(-betas * (t[i] - last)); last = t[i]; s = side[i]; e = np.searchsorted(EDGES, r[s])
            z[s, e] += 1.0; count[e] += 1; total[e] += r[s]; r[s] += 1.0; i += 1
        out[g] = z * np.exp(-betas * (grid[g] - last))
    r *= np.exp(-fast * (grid[-1] - last)); z *= np.exp(-betas * (grid[-1] - last)); return out

def let_the_data_draw(m, fast):
    """What a trade is worth in each group of r, relative to one that follows no other. And what the free curve gains over 1 / (1 + r)."""
    z, r, count, total, D = np.zeros((2, len(EDGES) + 1, 2)), np.zeros(2), np.zeros(len(EDGES) + 1), np.zeros(len(EDGES) + 1), {}
    for d in m.dates:
        t, side, _ = m.tape(d); Z = sorted_by_r(t, side.astype(np.int64), 5.0 * np.arange(1, 17_281), betas_for(TWO), betas_for((fast,))[0], z, r, count, total)[:-1]; D[d] = (Z[:, 0] - Z[:, 1]).reshape(len(Z), -1)
    after = m.dates[7:]; w = ev.calibrate(np.vstack([D[d] for d in after]), np.concatenate([m.tape(d)[2] for d in after]).astype(float))[1:].reshape(-1, 2)
    res = m.score({"free": known(D), "formula": known({d: damped.features(x, False) for d, x in damped.memories(m, m.dates, TWO, fast).items()})})
    return dict(mean_r=total / count, share_of_trades=count / count.sum(), weight={"4 s": w[:, 0] / w[0, 0], "67 s": w[:, 1] / w[0, 1]}, r2={k: ev.r2(x["loss"], x["loss0"]) for k, x in res.items()})

def let_the_likelihood_decide(m, fast):
    """With a base rate mu and one memory, a trade is new with probability mu / (mu + alpha beta r) = 1 / (1 + r / r0). So the shape is that of the formula. Here the
    likelihood chooses r0 as well, every day on the day before."""
    beta, r0, Z, z, r = betas_for((fast,)), [], {}, np.zeros((2, len(POWERS))), np.zeros(2)
    for d in m.dates:
        t, side, _ = m.tape(m.all[m.all.index(d) - 1]); p = fit(t, side.astype(np.int64), ev.DAY, beta); r0.append(np.mean([p["mu"][s] / (p["A"][s, s] * beta[0]) for s in (0, 1)]))
        t, side, _ = m.tape(d); out, z, r = damped.states(t, side.astype(np.int64), 5.0 * np.arange(1, 17_281), betas_for(POWERS), beta[0], z, r, 1 / r0[-1]); Z[d] = out[:-1].transpose(1, 0, 2)
    x = m.score({"both": known({d: damped.features(z) for d, z in Z.items()})})["both"]; return dict(r0=np.median(r0), r2=ev.r2(x["loss"], x["loss0"]))

def run(symbol):
    m, merged = Month(symbol, "2026-08", learn=31), Month(symbol, "2026-08", gap_ms=10, learn=31); plain, m.once = m.memories(m.dates, POWERS), merged.memories(m.dates, POWERS)
    r2 = lambda m, Z: {what: ev.r2(r["loss"], r["loss0"]) for what, r in m.score(
        {"ratios": known({d: ev.imbalance(*z) for d, z in Z.items()}), "differences": known({d: z[0] - z[1] for d, z in Z.items()}), "both": known({d: damped.features(z) for d, z in Z.items()})}).items()}
    lines = {"every trade": r2(m, plain), "bursts once": r2(merged, m.once)}
    for fast in (14, 16, 18, 19, 20): lines[f"damped, {2.0 ** fast / 1e3:.0f} ms"] = r2(m, damped.memories(m, m.dates, POWERS, fast))
    lines["log per second"] = r2(m, log_per_second(m)); print(symbol, "lines done", flush=True)
    p = neural.train([m.tape(d) for d in m.learn], "forecast", **NEURAL); net = engine.Runner(p); signals = {"neural Hawkes": known({d: (net.day(*m.tape(d)[:2]) @ p["read"] + p["read0"]).astype(float) for d in m.dates})}
    signals |= {f: known(contenders.signals(f, m, **s)) for f, s in NETWORKS.items()}; print(symbol, "networks done", flush=True)
    return dict(networks={f: ev.r2(r["loss"], r["loss0"]) for f, r in m.score(signals).items()}, lines=lines, moved_by_a_burst=ask(m, p, plain, damped.memories(m, m.dates, POWERS, FAST)),
                drawn_by_the_data={f"{2.0 ** f / 1e3:.0f} ms": let_the_data_draw(m, f) for f in (18, 19)}, chosen_by_the_likelihood={f"{2.0 ** f / 1e3:.0f} ms": let_the_likelihood_decide(m, f) for f in (18, 19)})

if __name__ == "__main__":
    with ProcessPoolExecutor(min(2, os.cpu_count())) as pool: res = dict(zip(COINS, pool.map(run, COINS)))
    for s, r in res.items():
        print(f"\n{s}, R2 on August\n" + "".join(f"  {f:18s}{x:8.4f}\n" for f, x in r["networks"].items()) + f"\n  {'':18s}{'ratios':>12s}{'differences':>12s}{'both':>12s}")
        for how, x in r["lines"].items(): print(f"  {how:18s}" + "".join(f"{v:12.4f}" for v in x.values()))
        print("  how far a burst moves the forecast" + "".join(f"{n:>9d}" for n in BURSTS))
        for how, x in r["moved_by_a_burst"].items(): print(f"  {how:32s}  " + "".join(f"{v:9.4f}" for v in x))
        for fast, x in r["drawn_by_the_data"].items():
            print(f"  damping {fast}: R2 of the differences with free weights {x['r2']['free']:.4f}, with 1 / (1 + r) {x['r2']['formula']:.4f}\n    mean r of the group " + "".join(f"{v:7.2f}" for v in x["mean_r"]) + "\n    1 / (1 + r)         " + "".join(f"{1 / (1 + v):7.2f}" for v in x["mean_r"]))
            for memory, v in x["weight"].items(): print(f"    memory of {memory:10s}" + "".join(f"{y:7.2f}" for y in v))
        for fast, x in r["chosen_by_the_likelihood"].items(): print(f"  damping {fast}: the likelihood chooses r0 = {x['r0']:.2f} and gets {x['r2']:.4f}. With r0 = 1 it is {r['lines']['damped, ' + fast]['both']:.4f}")
    runlog.save("12_open_the_box", dict(month="2026-08", networks_learn_from="2026-07", networks=NETWORKS | {"neural Hawkes": NEURAL}, half_lives=POWERS, damping=FAST, bursts=BURSTS, moments=MOMENTS), by_coin=res)
