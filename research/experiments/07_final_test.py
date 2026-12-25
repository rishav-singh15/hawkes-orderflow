"""The run on the locked days. Everything it does is fixed in report/PREREGISTRATION.md.

python research/experiments/07_final_test.py validation      a rehearsal, as often as you like
python research/experiments/07_final_test.py test            opens October and November 2026, once. Needs the tag prereg-v1
python research/experiments/07_final_test.py test --again    repeats it later, for checking, into a separate file
python research/experiments/07_final_test.py fresh           January 2027, days that did not exist when the plan was fixed"""
import os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from hawkesflow import evaluate as ev, final, forecasters as fc, model as m, runlog
from hawkesflow.data import ROOT, merge_bursts, read_raw, splits
from hawkesflow.fits import Fitter

PART = sys.argv[1]; UNLOCK, AGAIN = PART == "test", "--again" in sys.argv
CFG = final.settings(); LINE = final.line_up(CFG); NAMES, N_PAST = list(LINE), CFG["days_of_history"]
HAWKES = CFG["hawkes"]["model"]
RIVALS = {"best simple baseline": CFG["simple"]["model"], "regression at its best": CFG["b4"]["model"], "regression on the same memories": final.same_memories(CFG)}
FROZEN = ["config", "research/hawkesflow", "research/experiments/07_final_test.py", "report/PREREGISTRATION.md"]

def run(job):
    """One coin at one horizon: what every model lost on every day, and the likelihood of the Hawkes models."""
    symbol, h = job; dates, first = ev.period(PART); out, like = {}, {}
    for gap, names in final.by_gap(LINE).items():
        needs, last = fc.fits_needed(names), {}
        fitter = Fitter(symbol, **needs, tag=final.tag(gap))
        def each(day, t, side):
            s0 = lambda g: day.s0[:, [day.powers.index(p) for p in g]]
            for n, p in last.items():                       # yesterday's parameters on today's trades
                like.setdefault(n, []).append(m.loglik(p, t, side, ev.DAY, s0(needs["daily"][n])) / len(t))
            fitter(day, t, side); last.update({n: day.fits[n] for n in needs["daily"]})
        days = ev.walk(symbol, dates, h, final.powers_for(names), UNLOCK, each, merge_bursts(gap))
        out.update(ev.rolling(days, {n: fc.build(n) for n in names}, N_PAST, first))
    print(symbol, f"{h} s done", flush=True)
    return dict(constant=out["B1"]["loss0"], loss={n: out[n]["loss"] for n in NAMES}, hits={n: out[n]["hits"] for n in NAMES},
                loglik={n: np.array(v[first - 1:]) for n, v in like.items()})

def missing_share(symbol):
    """Share of each day's trade IDs that the file does not have."""
    out, last = {}, None
    for date in ev.period(PART, 0)[0]:
        ids = read_raw(symbol, date, UNLOCK).agg_id.to_numpy(); start = ids.min() if last is None else last + 1
        out[date] = 1 - len(ids) / float(ids.max() - start + 1); last = ids.max()
    return out

def compare(r, rival):
    gain, interval, p = ev.bootstrap_r2_gap(r["loss"][HAWKES], r["loss"][rival], r["constant"])
    base = ev.r2(r["loss"][rival], r["constant"])
    return dict(hawkes=HAWKES, rival=rival, gain=gain, interval=interval, p=p, rival_r2=base, gain_in_percent=100 * gain / base)

def holm(tests):
    """Three comparisons get a stricter bar than one: the smallest p counts three times, the next twice, the last once."""
    floor = 0.0
    for k, t in enumerate(sorted(tests, key=lambda t: t["p"])):
        floor = max(floor, min(1.0, (len(tests) - k) * t["p"])); t["p_holm"] = floor
        t["worth_it"] = bool(floor < 0.05 and t["gain_in_percent"] >= 10)

if __name__ == "__main__":
    name = {"validation": "07_rehearsal", "test": "07_final_test", "fresh": "07_fresh_test"}[PART] + ("_again" if AGAIN else "")
    if PART != "validation" and not AGAIN:
        git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)
        if (ROOT / f"results/{name}.json").exists(): sys.exit("These days have been opened already. Add --again to check the numbers.")
        if git("rev-parse", "prereg-v1").returncode: sys.exit("Write report/PREREGISTRATION.md, commit it and tag it prereg-v1 first.")
        if git("diff", "--quiet", "prereg-v1", "--", *FROZEN).returncode: sys.exit("The code or the plan has changed since the tag prereg-v1. Undo it, or explain it and tag again.")
    sp = splits(); symbols, dates = sp["symbols"], ev.period(PART, 0)[0]
    jobs = [(s, h) for h in (sp["horizon_primary_s"], *sp["horizons_secondary_s"]) for s in symbols]
    with ProcessPoolExecutor(min(2, os.cpu_count())) as pool:
        res = list(pool.map(run, jobs[:2]))                          # these also store the Hawkes fits that the others reuse
        res = dict(zip(jobs, res + list(pool.map(run, jobs[2:])))); missing = dict(zip(symbols, pool.map(missing_share, symbols)))
    left_out = {s: [d for d in dates if missing[s][d] > 0.01] for s in symbols}          # the rule of the plan
    for (s, h), r in res.items():
        keep = np.array([d not in left_out[s] for d in dates]); r["constant"] = r["constant"][keep]
        for part in ("loss", "hits", "loglik"): r[part] = {n: v[keep] for n, v in r[part].items()}

    tests = {s: {what: compare(res[s, 5], rival) for what, rival in RIVALS.items()} for s in symbols}
    for t in tests.values(): holm(list(t.values()))
    key = lambda s, h: f"{s} {h}s"
    r2 = {key(*k): {n: round(ev.r2(r["loss"][n], r["constant"]), 5) for n in NAMES} for k, r in res.items()}
    accuracy = {key(*k): {n: round(ev.balanced_accuracy(r["hits"][n]), 4) for n in NAMES} for k, r in res.items()}
    loglik = {s: {n: round(float(v.mean()), 4) for n, v in res[s, 5]["loglik"].items()} for s in symbols}
    for (s, h), r in res.items():
        print(f"\n{s}, {h} s ahead, {dates[0]} to {dates[-1]}, {len(r['constant'])} days scored")
        for n in NAMES: print(f"  {n:6s} R2 {r2[key(s, h)][n]:.4f}  balanced accuracy {accuracy[key(s, h)][n]:.3f}" + (f"  likelihood per event {loglik[s][n]:.4f}" if n in loglik[s] else ""))
    for s in symbols:
        print(f"\n{s}: {HAWKES} against")
        for what, t in tests[s].items():
            print(f"  {what} ({t['rival']}): {t['gain']:+.4f} ({t['gain_in_percent']:+.1f}%), 95% interval {t['interval'][0]:+.4f} to {t['interval'][1]:+.4f}, Holm p {t['p_holm']:.4f}, worth it: {t['worth_it']}")
    print("\ndays left out:", left_out)
    runlog.save(name, dict(part=PART, settings=CFG, ladder=fc.LADDER), confirmatory=tests, days_left_out=left_out,
                largest_missing_share={s: max(v.values()) for s, v in missing.items()}, r2=r2, balanced_accuracy=accuracy, loglik_per_event=loglik,
                days=dates, loss_constant={key(*k): r["constant"].round(4) for k, r in res.items()},
                loss={key(*k): {n: v.round(4) for n, v in r["loss"].items()} for k, r in res.items()})
