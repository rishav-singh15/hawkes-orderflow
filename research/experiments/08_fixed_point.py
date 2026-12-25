"""How few bits does the forecast need? Runs the whole-number engines over many days and compares R2 with doubles.

python research/experiments/08_fixed_point.py            validation days: cut one thing at a time, then all together
python research/experiments/08_fixed_point.py test       the chosen design on the locked days, after they were opened

Z  fraction bits of a memory         W  fraction bits of a weight
D  fraction bits of a decay factor   T  clock ticks per half-life, as a power of two
Q  fraction bits of an imbalance, so of every division, and of the forecast"""
import sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from hawkesflow import evaluate as ev, export, final, runlog
from hawkesflow.data import days, load_day, splits, to_arrays

PART = sys.argv[1] if len(sys.argv) > 1 else "validation"; UNLOCK = PART == "test"
FULL = dict(Z=16, W=16, D=18, T=10, Q=16)
CUTS = dict(Z=(12, 10, 8, 6, 4, 2), W=(12, 10, 8, 6, 4), D=(14, 12, 10, 8, 6), T=(8, 6, 4, 2, 1), Q=(12, 10, 8, 6, 4))   # as in replay.cpp
BUDGET = 1.0                                        # percent of R2 that all cuts together may cost; the five share it equally
label = lambda d: "".join(f"{k}{d[k]}" for k in "ZWDTQ")

def losses(job):
    """Squared errors of every engine, day by day, for one coin. `design` adds the chosen combination for each model."""
    symbol, design = job; cfg = final.settings(); dates, first = ev.period(PART); out = []
    extra = [f"-D{m.upper()}_DESIGN={','.join(str(bits[k]) for k in 'ZWDTQ')}" for m, bits in (design or {}).items()]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp); exe = export.compile_engine("replay.cpp", tmp / "replay", cfg, *extra)
        for date, weights, y in final.weights_by_day(symbol, dates, first, UNLOCK):
            t0, s0 = to_arrays(load_day(symbol, days("2026-06-01", date)[-2], UNLOCK), days("2026-06-01", date)[-2])
            t1, s1 = to_arrays(load_day(symbol, date, UNLOCK), date); warm = t0 > ev.DAY - 3600
            f = export.replay(exe, weights, np.r_[t0[warm] - ev.DAY, t1], np.r_[s0[warm], s1], tmp, cfg, warm=3600.0)
            out.append({n: float(((y - x) ** 2).sum()) for n, x in f.items()} | {"constant": float(((y - y.mean()) ** 2).sum())})
    return {n: np.array([d[n] for d in out]) for n in out[0]}

def cost(res, model, which):
    """Percent of R2 lost against the same model in doubles, averaged over the coins. R2 here is against the day's own mean."""
    r2 = lambda r, n: ev.r2(r[n], r["constant"]); doubles = final.settings()[model]["model"].replace("H3", "H2")
    return round(100 * float(np.mean([1 - r2(r, f"{model}/{which}") / r2(r, doubles) for r in res])), 3)

if __name__ == "__main__":
    symbols = splits()["symbols"]; models = ("b4", "hawkes")
    if PART == "validation":
        with ProcessPoolExecutor(2) as pool: res = list(pool.map(losses, [(s, None) for s in symbols]))
        table = {m: {k: {b: cost(res, m, label({**FULL, k: b})) for b in (FULL[k], *CUTS[k])} for k in CUTS} for m in models}
        for m in models:
            print(f"\n{m}: percent of R2 lost when one thing is cut and the rest stays at {label(FULL)}")
            for k, row in table[m].items(): print(f"  {k}: " + "  ".join(f"{b} bits {v:+.3f}%" for b, v in row.items()))
        design = {m: {k: min(b for b in (FULL[k], *CUTS[k]) if table[m][k][b] < BUDGET / len(CUTS)) for k in CUTS} for m in models}
    else:
        table, design = None, runlog.load("08_fixed_point_validation")["design"]
    with ProcessPoolExecutor(2) as pool: res = list(pool.map(losses, [(s, design) for s in symbols]))
    together = {m: cost(res, m, "design") for m in models}
    print(f"\n{PART}, all cuts together:"); [print(f"  {m} {label(design[m])}: {v:+.3f}% of R2 lost") for m, v in together.items()]
    runlog.save(f"08_fixed_point_{PART}", dict(part=PART, budget_percent=BUDGET, start=FULL), design=design, percent_of_r2_lost_together=together,
                percent_of_r2_lost_one_cut_at_a_time=table)
