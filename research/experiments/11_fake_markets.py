"""Fake markets, where the truth is known. When does a better likelihood stop giving a better forecast?

python research/experiments/11_fake_markets.py          about 15 minutes on two cores
Real days are read once, to learn into how many pieces real decisions are cut. That goes to results/11_burst_sizes.json."""
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from hawkesflow import evaluate as ev, runlog
from hawkesflow.data import ROOT, days, load_day, merge_bursts, to_arrays
from hawkesflow.model import betas_for, fit
from neuralflow import classic, fake

SPLIT = [0.0, 0.003, 0.006, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08, 0.12, 0.17, 0.22]      # chance that a decision is cut into pieces
SEEDS, HALF_LIVES, FIVE = 10, tuple(range(8, 28)), (10, 14, 18, 22, 26)
NONE = np.zeros((2, 60))

def burst_sizes(gap_ms=10, most=200):
    """How many bursts of k pieces there were, on every fifth develop day of both coins."""
    if (ROOT / "results/11_burst_sizes.json").exists(): return runlog.load("11_burst_sizes")["counts"]
    counts = {}
    for symbol in ("BTCUSDT", "ETHUSDT"):
        total = np.zeros(most + 1, int); trades = 0
        for d in days("2026-07-16", "2026-08-31")[::5]:
            t, side = to_arrays(load_day(symbol, d), d); first = np.searchsorted(t, merge_bursts(gap_ms)(t, side)[0]); trades += len(t)
            total += np.bincount(np.minimum(np.diff(np.r_[np.unique(first), len(t)]), most), minlength=most + 1)
        counts[symbol] = total, 1 - total.sum() / trades
    total = sum(c for c, _ in counts.values()).tolist()
    runlog.save("11_burst_sizes", dict(gap_ms=gap_ms), counts=total, share_of_later_pieces={s: round(x, 3) for s, (_, x) in counts.items()}); return total

def r2(signals, y):
    """Straight line on the first day, score on the second."""
    f = ev.apply(ev.calibrate(signals[0], y[0]), signals[1]); return ev.r2(((y[1] - f) ** 2).sum(), ((y[1] - y[0].mean()) ** 2).sum())

def both_goals(tape, y, powers):
    """Fit on day one: once for the likelihood, once for the forecast. Returns the gain in likelihood per trade, the squared error, and both scores."""
    D = [ev.Day(i, t, s, 5.0, powers, np.zeros((2, len(powers))), NONE) for i, (t, s) in enumerate(tape)]
    X = [np.hstack(d.memory(powers)) for d in D]; (t, s), T = tape[0], ev.DAY
    p = fit(t, s, T, betas_for(powers)); rate = len(t) / 2 / T; g = classic.fit_forecast(X[0], y[0], powers, p["A"], rate)
    return p["ll"] / len(t) - (np.log(rate) - 1), g["mse"], *(r2([classic.signal(w, x) for x in X], y) for w in (p, g))

def run(job):
    split, seed, sizes = job; M = fake.market(split, sizes, seed)
    decisions, tape = [m[:2] for m in M], [m[2:] for m in M]; once = [merge_bursts(10)(*m) for m in tape]
    y = [ev.imbalance(*ev.step_counts(*m, 5.0)[:, 1:]) for m in tape]                    # the target always counts every trade
    truth = dict(mu=fake.MU, A=fake.A, betas=betas_for(fake.POWERS))
    D = [ev.Day(i, *m, 5.0, fake.POWERS, np.zeros((2, 2)), NONE) for i, m in enumerate(decisions)]
    one = np.array([both_goals(tape, y, (p,)) for p in HALF_LIVES]); L, F = one[:, 0].argmax(), one[:, 1].argmin()
    five, merged = both_goals(tape, y, FIVE), both_goals(once, y, FIVE)
    return dict(split=split, seed=seed, share=1 - sum(len(d[0]) for d in decisions) / sum(len(m[0]) for m in tape), rate=len(tape[0][0]) / ev.DAY,
                half_life_likelihood=HALF_LIVES[L], half_life_forecast=HALF_LIVES[F], gain_by_half_life=one[:, 0], r2_by_half_life=one[:, 2],
                r2=dict(one_likelihood=one[L, 2], one_forecast=one[F, 3], five_likelihood=five[2], five_forecast=five[3],
                        merged_likelihood=merged[2], merged_forecast=merged[3], truth=r2([classic.signal(truth, np.hstack(d.memory(fake.POWERS))) for d in D], y)))

if __name__ == "__main__":
    sizes = burst_sizes()
    with ProcessPoolExecutor(os.cpu_count()) as pool: runs = list(pool.map(run, [(s, 100 + k, sizes) for s in SPLIT for k in range(SEEDS)]))
    print(f"{'pieces':>7} {'likelihood picks':>17}  " + "  ".join(runs[0]["r2"]))
    for s in SPLIT:
        R = [r for r in runs if r["split"] == s]; picks = sorted({2.0 ** r["half_life_likelihood"] / 1e6 for r in R})
        print(f"{np.mean([r['share'] for r in R]):7.3f} {str([round(p, 4) for p in picks])[:17]:>17}  " + "  ".join(f"{np.mean([r['r2'][k] for r in R]):{len(k)}.4f}" for k in R[0]["r2"]))
    runlog.save("11_fake_markets", dict(split=SPLIT, seeds=SEEDS, half_lives=HALF_LIVES, five=FIVE, gap_ms=1.0, mu=fake.MU, A=fake.A, powers=fake.POWERS), runs=runs)
