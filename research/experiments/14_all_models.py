"""October and November: the 2x2 of model and goal, the machine learning rivals, and what the networks know.

python research/experiments/14_all_models.py          about two and a half hours on two cores, a third of it for simulated futures
These days are no longer locked. Part 1 has opened them, and I know how its models did. But no setting of a new model was chosen on them.
The clean test of the new models is February 2027 (report/PREREGISTRATION_2.md, 18_february.py)."""
import os, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import yaml
from hawkesflow import evaluate as ev, forecasters as fc, model, runlog
from hawkesflow.data import ROOT, merge_bursts
from hawkesflow.fits import Fitter
from neuralflow import classic, contenders, damped
from neuralflow.arena import LEARN, PAST, Month, fetch, known, workers

COINS, GAPS, RUNS = ("BTCUSDT", "ETHUSDT"), (0, 10), dict(net=3, trees=1, gru=3, neural=3)          # trees have hardly anything random in them
PICK = yaml.safe_load((ROOT / "research/neuralflow/settings.yaml").read_text()); PICK["neural_likelihood"] = PICK["neural"]      # the same network, only the goal differs
FIVE, FOUR = fc.LADDER[5], (19, 21, 23, 26)

def signals(family, m, run=0):
    return contenders.signals(family, m, run, **PICK[family])

def train(job):
    """One training run of one network. The forecasts go to data/signals."""
    symbol, month, gap, family, run, unlock = job; start = time.time(); signals(family, Month(symbol, month, gap, unlock), run)
    print(*job[:5], f"{time.time() - start:.0f} s", flush=True)

def classic_forecast(past, today):
    """The classic Hawkes model with the weights that would have forecast the last seven days best."""
    M = np.vstack([np.hstack(d.memory(FIVE)) for d in past]); y = np.concatenate([d.y for d in past]); rate = np.mean([d.steps.sum() for d in past]) / (2 * ev.DAY)
    p = classic.fit_forecast(M, y, FIVE, past[-1].fits["H2:5"]["A"], rate); return [(fc.ALL, lambda d: classic.signal(p, np.hstack(d.memory(FIVE))), p)]

def once_a_month(m, powers):
    """The regression of Part 1, but trained like a network: once, on the 62 days before the month."""
    X = {d: ev.imbalance(*Z) for d, Z in m.memories(m.all, powers).items()}; w = ev.calibrate(np.vstack([X[d] for d in m.learn]), m.targets()); return {d: ev.apply(w, X[d]) for d in m.dates}

def score(job):
    """One coin, one month, one burst length. {model: what it lost on every day}, the log-likelihoods per trade, and "signal": the share of the likelihood
    network's forecast that is not just the noise of 32 simulated futures. It follows from how well two halves of them agree."""
    symbol, month, gap, unlock = job; m = Month(symbol, month, gap, unlock)
    if gap == 3: return m.score({"regression": fc.build("B4:3"), "regression, once a month": known(once_a_month(m, fc.LADDER[3]))}, fc.LADDER[3]), {}
    L, like = signals("neural_likelihood", m), []; fitter = Fitter(symbol, daily={"H2:5": FIVE}, tag=f"-burst{gap}ms" if gap else "")
    def each(day, t, side):
        if like: like[-1] = model.loglik(like[-1], t, side, ev.DAY, day.s0[:, [day.powers.index(p) for p in FIVE]]) / len(t)      # yesterday's parameters on today's trades
        fitter(day, t, side); like.append(day.fits["H2:5"])
    models = {"classic, likelihood": fc.build("H2:5"), "classic, forecast": classic_forecast, "neural, likelihood": known({d: ev.imbalance(*(x[1:, :2] + x[1:, 2:4]).T) for d, x in L.items()}),
              "neural, forecast": known(signals("neural", m)), "line on the state of the likelihood network": known({d: x[1:, 4:] for d, x in L.items()}),
              "ratios": lambda past, today: [(fc.ALL, lambda d: ev.imbalance(*d.memory(FOUR)), None)]}
    if gap == 0:
        Z = damped.memories(m, m.dates, FOUR, 18); models |= {"damped ratios": known({d: ev.imbalance(*z) for d, z in Z.items()}), "damped ratios and differences": known({d: damped.features(z) for d, z in Z.items()})}
        models |= {"damped": known(signals("damped", m)), "differences only": known(contenders.damped_line(m, 0, **contenders.SETTINGS["damped"][0]))}
        models |= {f"{f}/{k}": known(signals(f, m, k)) for f in RUNS for k in range(RUNS[f])}
    out = m.score(models, sorted({*FIVE, *FOUR}), each)
    halves = [np.corrcoef(ev.imbalance(*L[d][1:, :2].T), ev.imbalance(*L[d][1:, 2:4].T))[0, 1] for d in m.dates[PAST:]]
    return out, {"classic": np.array(like[PAST - 1:-1]), "neural": np.array([L[d][0, 0] for d in m.dates[PAST:]]), "signal": np.array([2 * r / (1 + r) for r in halves])}

def everything(months, unlock):
    """Trains what is missing, scores all, and puts the months together. {coin: {(gap, model): losses per day}}, constant losses, log-likelihoods."""
    jobs = [(s, mo, g, f, k, unlock) for g in GAPS for f in ("neural_likelihood", *RUNS) for k in range(RUNS.get(f, 1) if g == 0 else 1)
            if g == 0 or f.startswith("neural") for mo in months for s in COINS]
    with ProcessPoolExecutor(workers()) as pool:
        list(pool.map(fetch, [(s, months, unlock) for s in COINS])); list(pool.map(train, jobs)); parts = [(s, mo, g) for s in COINS for g in (3, *GAPS) for mo in months]; res = dict(zip(parts, pool.map(score, [(*x, unlock) for x in parts])))
    loss, constant, like = {s: {} for s in COINS}, {}, {s: {} for s in COINS}
    for s in COINS:
        for g in (3, *GAPS):
            first = [res[s, mo, g] for mo in months]
            for n in first[0][0]: loss[s][g, n] = np.concatenate([r[0][n]["loss"] for r in first])
            for n in first[0][1]: like[s][g, n] = np.concatenate([r[1][n] for r in first])
            constant[s] = np.concatenate([r[0][next(iter(r[0]))]["loss0"] for r in first])
        for g in GAPS:                                               # what the likelihood network would lose without the noise of 32 futures: noise shrinks the part it explains by the factor "signal"
            loss[s][g, "neural, likelihood, endless futures"] = constant[s] - (constant[s] - loss[s][g, "neural, likelihood"]) / like[s][g, "signal"].mean()
        for f in RUNS: loss[s][0, f] = np.mean([loss[s][0, f"{f}/{k}"] for k in range(RUNS[f])], axis=0)                     # what one training run loses on average
    return loss, constant, like

def compare(loss, constant, pairs):
    """{question: gain in R2, interval, p}, with Holm's correction over all questions asked about one coin (as in Part 1)."""
    out = {}
    for what, a, b in pairs:
        gain, interval, p = ev.bootstrap_r2_gap(loss[a], loss[b], constant); out[what] = dict(gain=gain, interval=interval, p=p, gain_in_percent=100 * gain / ev.r2(loss[b], constant))
    floor = 0.0
    for k, t in enumerate(sorted(out.values(), key=lambda t: t["p"])):
        floor = max(floor, min(1.0, (len(out) - k) * t["p"])); t["p_holm"] = floor; t["worth_it"] = bool(floor < 0.05 and t["gain_in_percent"] >= 10)
    return out

QUESTIONS = [("neural: forecast instead of likelihood", (0, "neural, forecast"), (0, "neural, likelihood, endless futures")), ("classic: forecast instead of likelihood", (0, "classic, forecast"), (0, "classic, likelihood")),
             ("trained on the likelihood: neural instead of classic", (0, "neural, likelihood, endless futures"), (0, "classic, likelihood")),
             ("trained on the forecast: neural instead of classic", (0, "neural, forecast"), (0, "classic, forecast")), ("damped instead of the regression of Part 1", (0, "damped"), (3, "regression")),
             ("neural instead of the regression of Part 1", (0, "neural"), (3, "regression")), ("neural instead of damped", (0, "neural"), (0, "damped"))]

def report(name, loss, constant, like, **config):
    r2 = {s: {f"{g} ms | {n}": round(ev.r2(x, constant[s]), 5) for (g, n), x in loss[s].items()} for s in COINS}; tests = {s: compare(loss[s], constant[s], QUESTIONS) for s in COINS}
    for n in r2[COINS[0]]: print(f"{n:58s}" + "".join(f"{r2[s][n]:9.4f}" for s in COINS))
    for s in COINS:
        print(f"\n{s}   log-likelihood per trade on unseen days: " + ", ".join(f"{g} ms {n} {x.mean():.3f}" for (g, n), x in like[s].items() if n != "signal"))
        for g in GAPS: print(f"  {g} ms: {like[s][g, 'signal'].mean():.3f} of what the likelihood network forecasts from 32 futures is signal, the rest is noise")
        for q, t in tests[s].items(): print(f"  {q:55s} gain {t['gain']:+.4f} ({t['gain_in_percent']:+.1f}%), 95% {t['interval'][0]:+.4f} to {t['interval'][1]:+.4f}, p after Holm {t['p_holm']:.4f}" + ("  worth it" if t["worth_it"] else ""))
    runlog.save(name, dict(learn_days=LEARN, days_for_the_line=PAST, runs=RUNS, burst_gaps_ms=[3, *GAPS], settings=PICK, **config), r2=r2, comparisons=tests,
                loglik_per_trade={s: {f"{g} ms | {n}": round(float(x.mean()), 4) for (g, n), x in like[s].items() if n != "signal"} for s in COINS},
                signal_in_32_futures={s: {f"{g} ms": round(float(like[s][g, "signal"].mean()), 4) for g in GAPS} for s in COINS},
                loss_per_day={s: {f"{g} ms | {n}": np.round(x, 3) for (g, n), x in loss[s].items()} for s in COINS}, constant_loss_per_day={s: np.round(constant[s], 3) for s in COINS})

def horizon(job):
    """The two regressions once more, one or thirty seconds ahead. A look, not a test."""
    symbol, month, h = job; m = Month(symbol, month, 0, True); Z = damped.memories(m, m.dates, FOUR, 18, float(h))
    score = lambda name, model, powers, gap: ev.rolling(ev.walk(symbol, m.dates, float(h), powers, True, change=merge_bursts(gap)), {name: model}, PAST, PAST)
    return score("regression", fc.build("B4:3"), fc.LADDER[3], 3) | score("damped", known({d: damped.features(z) for d, z in Z.items()}), (22,), 0)

if __name__ == "__main__":
    months = ("2026-10", "2026-11"); report("14_all_models", *everything(months, unlock=True), months=months)
    jobs = [(s, mo, h) for s in COINS for h in (1, 30) for mo in months]
    with ProcessPoolExecutor(min(2, os.cpu_count())) as pool: res = dict(zip(jobs, pool.map(horizon, jobs)))
    r2 = {s: {f"{h} s": {n: round(ev.r2(*(np.concatenate([res[s, mo, h][n][k] for mo in months]) for k in ("loss", "loss0"))), 5) for n in ("regression", "damped")} for h in (1, 30)} for s in COINS}
    print("\nother horizons, R2:", r2); runlog.save("14_other_horizons", dict(months=months), r2=r2)
