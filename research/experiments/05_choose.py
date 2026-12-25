"""The validation days choose the settings, by a rule that was written down first (log, entry 11).

For each family: take the best average R2 over the two coins, then the cheapest setting within 1% of it.
Writes config/final.yaml.          python research/experiments/05_choose.py"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import yaml
from hawkesflow import evaluate as ev, forecasters as fc, runlog
from hawkesflow.data import ROOT, merge_bursts, splits
from hawkesflow.fits import Fitter

PART = sys.argv[1] if len(sys.argv) > 1 else "validation"        # "develop" rehearses it and writes no config
N_PAST, GAPS = 7, (0, 3, 10, 30)
B2, B3 = [f"B2:{p}" for p in range(20, 26)], [f"B3:{n}" for n in (8, 16, 32, 60)]
B4, H = [f"B4:{k}" for k in (2, 3, 4, 5, 7)], ["H1:1", *(f"H2:{k}" for k in (2, 3, 4, 5, 7))]
POWERS = sorted({*range(20, 26), *(p for g in fc.LADDER.values() for p in g)})

def cost(name):
    """Order of cost inside a family: memories, or lags. H3 costs an extra refit every hour."""
    return int(name.partition(":")[2] or 0) + 0.5 * (name[:2] == "H3")

def run(job):
    """One coin with one burst length. Gives {model: R2}."""
    symbol, gap = job; names = ["B1", *B2, *B3, *B4, *H, *(["H3:5"] if gap == 10 else [])]
    dates, first = ev.period(PART)
    fitter = Fitter(symbol, **fc.fits_needed(names), tag=f"-burst{gap}ms" if gap else "")
    days = ev.walk(symbol, dates, 5.0, POWERS, each=fitter, change=merge_bursts(gap))
    out = ev.rolling(days, {n: fc.build(n) for n in names}, N_PAST, first)
    print(symbol, f"gap {gap} ms done", flush=True)
    return {n: ev.r2(r["loss"], r["loss0"]) for n, r in out.items()}

def pick(mean, families):
    pool = {k: v for k, v in mean.items() if fc.family(k[0]) in families}
    good = [k for k, v in pool.items() if v >= 0.99 * max(pool.values())]
    return min(good, key=lambda k: (cost(k[0]), -mean[k]))

if __name__ == "__main__":
    symbols = splits()["symbols"]; jobs = [(s, g) for s in symbols for g in GAPS]
    with ProcessPoolExecutor(min(4, os.cpu_count())) as pool: r2 = dict(zip(jobs, pool.map(run, jobs)))
    mean = {(n, g): float(np.mean([r2[s, g][n] for s in symbols])) for g in GAPS for n in r2[symbols[0], g]}
    print(f"\n{PART}: average R2 of both coins\n{'':8s}" + "".join(f"{g:>7d} ms" for g in GAPS))
    for n in dict.fromkeys(n for n, _ in mean): print(f"{n:8s}" + "".join(f"{mean[n, g]:10.4f}" if (n, g) in mean else " " * 10 for g in GAPS))

    chosen = {"simple": pick(mean, ["B1", "B2", "B3"]), "b4": pick(mean, ["B4"]), "hawkes": pick(mean, ["H"])}
    each = {f: pick(mean, [f]) for f in ("B1", "B2", "B3")}
    print("\nchosen:", chosen, "\nbest of each simple kind:", each)
    dates, first = ev.period(PART); flat = lambda d: {f"{n} {g}ms": round(v, 5) for (n, g), v in d.items()}
    runlog.save(f"05_choose_{PART}", dict(part=PART, horizon_s=5, n_past=N_PAST, first_scored_day=dates[first], last_day=dates[-1], burst_gaps_ms=GAPS, ladder=fc.LADDER),
                average_r2=flat(mean), chosen=chosen, best_of_each_simple_kind=each,
                r2_by_coin={s: flat({(n, g): v for g in GAPS for n, v in r2[s, g].items()}) for s in symbols})
    if PART == "validation":
        model = lambda k: dict(model=k[0], burst_gap_ms=k[1])
        text = "# Chosen on the validation days by research/experiments/05_choose.py. Frozen by the git tag prereg-v1.\n"
        text += yaml.safe_dump(dict(days_of_history=N_PAST, **{k: model(v) for k, v in {**chosen, **each}.items()}), sort_keys=False)
        (ROOT / "config/final.yaml").write_text(text); print("\n" + text)
