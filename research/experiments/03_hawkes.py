"""H1, H2 and H3: which half-lives, which refit window. Likelihood and forecast score side by side, because
they do not have to agree.

Develop days only.

python research/experiments/03_hawkes.py BTCUSDT          all trades
python research/experiments/03_hawkes.py BTCUSDT 10       bursts under 10 ms merged first"""
import sys
import numpy as np
from scipy.stats import kstest
from hawkesflow import data, evaluate as ev, forecasters as fc, model as m, runlog
from hawkesflow.fits import Fitter

symbol, part = sys.argv[1], "develop"
BURST = float(sys.argv[2]) if len(sys.argv) > 2 else 0          # merge same-side trades closer than this many ms
LABEL = symbol + (f"_burst{BURST:g}ms" if BURST else "")
N_PAST = 7
SINGLE = {f"H1 2^{p} us": (p,) for p in (8, 9, 10, 11, 12, 14, 16, 18, 20, 21, 22, 23)}
GRIDS = {"H2 3 wide": (8, 16, 24), "H2 4 wide": (8, 13, 18, 23), "H2 5 starter": m.HALF_LIVES,
         "H2 5 slow": (12, 15, 18, 21, 24), "H2 7 fine": (8, 11, 14, 17, 20, 23, 26),
         "H2 5 no ms": (16, 18, 20, 22, 24), "H2 4 no ms": (18, 20, 22, 24),          # added after the first run, see the log
         "H2 5 to 67 s": (10, 14, 18, 22, 26), "H2 4 to 67 s": (14, 18, 22, 26)}      # added after entry 9 of the log
HOURLY = {f"H3 last {h} h": (m.HALF_LIVES, h) for h in (2, 4, 8, 24)}
if BURST:                                                                               # the hopeless ones were sorted out on all trades
    SINGLE = {n: g for n, g in SINGLE.items() if g[0] >= 20}; HOURLY = {n: v for n, v in HOURLY.items() if v[1] == 24}
KS_FOR = "H2 4 to 67 s" if BURST else "H2 5 starter"                                     # the model that gets the fit check

daily = {**SINGLE, **GRIDS}
powers = sorted({p for g in daily.values() for p in g})
dates, first = ev.period(part)
fitter, last = Fitter(symbol, daily, HOURLY, tag=f"-burst{BURST:g}ms" if BURST else ""), {}
like, ks, ratio, qq = {n: [] for n in ("Poisson", *daily)}, [], [], {}
SHARE = np.r_[np.arange(1, 100), 99.5, 99.9] / 100                                        # points of the Q-Q plot

def each(day, t, side):
    """Fit today, but first score today's events with yesterday's parameters."""
    if last:
        n, mu = np.bincount(side), last["n"] / ev.DAY
        like["Poisson"].append(float(((n * np.log(mu)).sum() - mu.sum() * ev.DAY) / len(t)))
        for name, g in daily.items():
            s0 = day.s0[:, [day.powers.index(p) for p in g]]
            like[name].append(float(m.loglik(last[name], t, side, ev.DAY, s0) / len(t)))
        s0 = day.s0[:, [day.powers.index(p) for p in daily[KS_FOR]]]
        gaps = [m.rescaled_gaps(last[KS_FOR], t, side, i, s0) for i in (0, 1)]            # should look like Exp(1)
        ks.append([float(kstest(g, "expon").statistic) for g in gaps])
        qq.update(date=day.date, model=KS_FOR, wanted=-np.log(1 - SHARE), buys=np.quantile(gaps[0], SHARE), sells=np.quantile(gaps[1], SHARE))
    fitter(day, t, side)
    last.update({n: day.fits[n] for n in daily}, n=np.bincount(side))
    ratio.append(round(m.branching_ratio(day.fits[KS_FOR]["A"]), 4))

models = {**{n: fc.hawkes(n, g) for n, g in daily.items()}, **{n: fc.hawkes_hourly(n, g) for n, (g, _) in HOURLY.items()},
          **{n.replace("H2", "B4"): fc.b4(g) for n, g in GRIDS.items()}}
scores = ev.rolling(ev.walk(symbol, dates, 5.0, powers, each=each, change=data.merge_bursts(BURST)), models, N_PAST, first)
like = {n: float(np.mean(v[first - 1:])) for n, v in like.items()}

print(symbol, part, f"{dates[first]} to {dates[-1]}\n{'model':18s} {'loglik/event':>12s} {'forecast R2':>12s} {'balanced acc':>12s}")
print(f"{'Poisson':18s} {like['Poisson']:12.4f}")
for n, r in scores.items():
    print(f"{n:18s} {like.get(n, np.nan):12.4f} {ev.r2(r['loss'], r['loss0']):12.4f} {ev.balanced_accuracy(r['hits']):12.3f}")
print(KS_FOR, "KS distance on unseen days, buys and sells:", np.mean(ks[first - 1:], axis=0).round(4), "| branching ratio", min(ratio), "to", max(ratio))

runlog.save(f"03_hawkes_{LABEL}",
            dict(symbol=symbol, part=part, horizon_s=5, burst_gap_ms=BURST, n_past=N_PAST, first_scored_day=dates[first], half_lives_us_log2={**daily, **{n: g for n, (g, _) in HOURLY.items()}}),
            loglik_per_event_unseen=like, r2={n: round(ev.r2(r["loss"], r["loss0"]), 5) for n, r in scores.items()},
            balanced_accuracy={n: round(ev.balanced_accuracy(r["hits"]), 4) for n, r in scores.items()},
            fit_check_model=KS_FOR, ks_unseen_days_buys_sells=np.round(ks[first - 1:], 4), branching_ratio_by_day=dict(zip(dates, ratio)),
            qq_last_day={k: v if isinstance(v, str) else np.round(v, 4) for k, v in qq.items()}, scored_days=dates[first:],
            loss={n: r["loss"].round(4) for n, r in scores.items()}, loss_constant=scores["H2 5 starter"]["loss0"].round(4))
