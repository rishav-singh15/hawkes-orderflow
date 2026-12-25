"""B0 to B4 with every setting, on the develop days.

python research/experiments/02_baselines.py BTCUSDT          all trades
python research/experiments/02_baselines.py BTCUSDT 10       bursts under 10 ms merged first"""
import sys
import numpy as np
from hawkesflow import data, evaluate as ev, forecasters as fc, runlog
from hawkesflow.model import HALF_LIVES

symbol, part = sys.argv[1], "develop"
BURST = float(sys.argv[2]) if len(sys.argv) > 2 else 0          # merge same-side trades closer than this many ms
LABEL = symbol + (f"_burst{BURST:g}ms" if BURST else "")
SPEEDS = range(17, 27)                                  # moving-rate half-lives: 0.13 s to 67 s
candidates = {"B1 last window": fc.b1,
              **{f"B2 moving rate, 2^{p} us": fc.b2(p) for p in SPEEDS},
              **{f"B3 VAR, {n} lags": fc.b3(n) for n in (1, 2, 4, 8, 16, 32, 60)},
              "B4 multi-speed regression": fc.b4(HALF_LIVES)}

dates, first = ev.period(part)
days = list(ev.walk(symbol, dates, 5.0, sorted({*SPEEDS, *HALF_LIVES}), change=data.merge_bursts(BURST)))
print(symbol, part, f"scoring {dates[first]} to {dates[-1]}, {len(dates) - first} days")

# R2 is always measured against the same constant, the mean of the last 7 days, so all columns can be compared.
runs = {n: ev.rolling(days, candidates, n, first) for n in (1, 3, 7, 14)}
constant = runs[7]["B1 last window"]["loss0"]
scores = {name: {n: round(ev.r2(r[name]["loss"], constant), 5) for n, r in runs.items()} for name in candidates}
for name, by_n in scores.items():
    print(f"{name:28s}", *(f"{n}d {s:.4f}" for n, s in by_n.items()), f" balanced accuracy {ev.balanced_accuracy(runs[7][name]['hits']):.3f}")

# Two checks that the timing is right. Shuffled targets must score about zero. If the target is swapped for the
# window that has just ended, the models already know the answer, so the score must jump.
rng, real, checks = np.random.default_rng(0), [d.y for d in days], {}
for check, change in {"shuffled": rng.permutation, "already known": lambda y: np.r_[0.0, y[:-1]]}.items():
    for d, y in zip(days, real): d.y = change(y)
    few = {n: candidates[n] for n in ("B1 last window", "B2 moving rate, 2^20 us", "B3 VAR, 4 lags", "B4 multi-speed regression")}
    checks[check] = {n: round(ev.r2(r["loss"], r["loss0"]), 4) for n, r in ev.rolling(days, few, 7, first).items()}
    print(check, checks[check])

runlog.save(f"02_baselines_{LABEL}", dict(symbol=symbol, part=part, horizon_s=5, burst_gap_ms=BURST, first_scored_day=dates[first], n_past_tried=[1, 3, 7, 14]),
            r2_by_days_of_history=scores, timing_checks=checks, scored_days=dates[first:],
            balanced_accuracy={n: round(ev.balanced_accuracy(r["hits"]), 4) for n, r in runs[7].items()},
            loss_7_days_history={n: r["loss"].round(4) for n, r in runs[7].items()}, loss_constant=constant.round(4))
