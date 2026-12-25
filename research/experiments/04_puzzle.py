"""Why does the Hawkes model with the better likelihood give the worse forecast? One cause at a time, develop days only.

python research/experiments/04_puzzle.py BTCUSDT"""
import sys
import numpy as np
from hawkesflow import evaluate as ev, forecasters as fc, runlog
from hawkesflow.data import merge_bursts
from hawkesflow.fits import Fitter
from hawkesflow.model import HALF_LIVES as G, betas_for

symbol, N_PAST = sys.argv[1], 7
dates, first = ev.period("develop")
POWERS = sorted({*G, 22})

def direct(powers):
    """The Hawkes memories, but with weights fitted straight on the next step's counts. This is close to B4:
    the only difference is that B4 turns each memory into an imbalance first."""
    x = lambda d: np.hstack(d.memory(powers))
    def model(past, today):
        w = ev.calibrate(np.vstack([x(d) for d in past]), np.hstack([d.steps[:, 1:] for d in past]).T)
        return [(fc.ALL, lambda d: ev.imbalance(*np.maximum(ev.apply(w, x(d)), 0.0).T), w)]
    return model

def scaled(name, powers):
    """Expected buys minus expected sells, divided by what the recent rate alone would give (16.8 s memory)."""
    def model(past, today):
        def signal(d):
            n = fc.expected_counts(past[-1].fits[name], powers, d)
            return (n[0] - n[1]) / np.maximum(d.memory([24]).sum(axis=(0, 2)) * betas_for(24) * d.h, 1.0)
        return [(fc.ALL, signal, None)]
    return model

plain = {"B1": fc.b1, "B2 4.2 s": fc.b2(22), "B4": fc.b4(G), "H1 4.2 s": fc.hawkes("H1", (22,)), "H2": fc.hawkes("H2", G)}
def run(models, burst_ms=0):
    fitter = Fitter(symbol, {"H1": (22,), "H2": G}, tag=f"-burst{burst_ms:g}ms" if burst_ms else "")
    return ev.rolling(ev.walk(symbol, dates, 5.0, POWERS, each=fitter, change=merge_bursts(burst_ms)), models, N_PAST, first)

runs = run({**plain, "3. weights fitted on the counts": direct(G), "4. difference over recent volume: H2": scaled("H2", G)})
merged = {ms: run(plain, ms) for ms in (0.1, 0.3, 1, 3, 10, 100)}
runs.update({f"1. bursts under 1 ms merged: {n}": r for n, r in merged[1].items()})
r2 = {n: round(ev.r2(r["loss"], r["loss0"]), 5) for n, r in runs.items()}
print(symbol, f"{dates[first]} to {dates[-1]}"); print(*(f"{n:42s} {v:.4f}" for n, v in r2.items()), sep="\n")
gaps = {n: ev.bootstrap_r2_gap(r["loss"], runs["H2"]["loss"], runs["H2"]["loss0"]) for n, r in runs.items() if n[0].isdigit() and "B" not in n.split(":")[-1]}
for n, (gap, ci, _) in gaps.items(): print(f"  gain over plain H2: {n:42s} {gap:+.4f}  95% interval {ci[0]:+.4f} to {ci[1]:+.4f}")
sweep = {ms: {n: round(ev.r2(r[n]["loss"], r[n]["loss0"]), 5) for n in ("B2 4.2 s", "B4", "H2")} for ms, r in merged.items()}
print("how long is a burst?", *(f"  {ms} ms {v}" for ms, v in sweep.items()), sep="\n")
runlog.save(f"04_puzzle_{symbol}", dict(symbol=symbol, part="develop", horizon_s=5, n_past=N_PAST, half_lives_us_log2=G),
            r2=r2, r2_by_burst_gap_ms=sweep, gain_over_h2={n: dict(gap=g, interval=ci) for n, (g, ci, _) in gaps.items()}, scored_days=dates[first:],
            loss={n: r["loss"].round(4) for n, r in runs.items()}, loss_constant=runs["H2"]["loss0"].round(4))
