"""How few bits does the damped regression need? Its cheapest form, the differences of two memories, because there nothing has to be divided.

python research/experiments/16_fixed_point.py          about ten minutes on two cores, on September

Z  fraction bits of a memory         W  fraction bits of a weight        D  fraction bits of a decay factor
T  clock ticks per half-life, as a power of two      R  fraction bits of r, the trades that a side has just made
M  the table for 1 / (1 + r) has 2^M entries         Q  fraction bits of the forecast

Part 1 cut each of them alone (08_fixed_point.py). Here they are cut one after the other, because the clock and the decay factors hang together: with
1,024 ticks per half-life a factor of one tick is so close to one that few bits round it to exactly one, and the memory never fades."""
import tempfile
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from hawkesflow import evaluate as ev, runlog
from neuralflow import contenders, export
from neuralflow.arena import PAST, Month

COINS, MONTH, SETTING = ("BTCUSDT", "ETHUSDT"), "2026-09", contenders.SETTINGS["damped"][0]
START = dict(Z=16, W=22, D=18, T=10, R=16, M=10, Q=16)
CUTS = dict(T=(8, 6, 4, 2, 1), D=(14, 12, 10, 8, 7, 6, 5), R=(12, 10, 8, 6, 4, 2), M=(6, 5, 4, 3, 2, 1), Z=(14, 12, 10, 9, 8, 7, 6), W=(18, 16, 14, 13, 12, 11, 10), Q=(12, 10, 9, 8))      # going on to 6 bits for the answer saves two flip-flops and costs 0.15% of R2, so Q stops at 8
BUDGET = 1.0                                                         # percent of R2 that all cuts together may cost. After the first cut a seventh of it may be gone, and so on
label = lambda d: "".join(f"{k}{d[k]}" for k in "ZWDTRMQ")

def losses(job):
    """Squared errors of the engine in doubles and of every whole-number version, day by day, for one coin."""
    symbol, designs = job; m = Month(symbol, MONTH); X = contenders.damped_line(m, 0, **SETTING); out = []
    macro = " ".join(f"WHOLE({','.join(str(d[k]) for k in 'ZWDTRMQ')})" for d in designs)
    pick = dict(damped=SETTING, net=dict(inputs="plain", H=8), trees=dict(inputs="plain"), gru=dict(D=8), neural=dict(D=8))          # the others are only there to compile
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp); exe = export.program(pick, tmp, f"-DBITS={macro}")
        for i in range(PAST, len(m.dates)):
            past, day = m.dates[i - PAST:i], m.dates[i]; y = m.tape(day)[2].astype(float); w = ev.calibrate(np.vstack([X[d] for d in past]), np.concatenate([m.tape(d)[2] for d in past]).astype(float))
            (t0, s0, _), (t1, s1, _) = m.tape(past[-1]), m.tape(day); late = t0 > ev.DAY - 3600
            f = export.replay(exe, {"differences": np.r_[0.0, w]}, np.r_[t0[late] - ev.DAY, t1], np.r_[s0[late], s1], tmp)
            out.append({n: float(((y - x) ** 2).sum()) for n, x in f.items()} | {"constant": float(((y - y.mean()) ** 2).sum())})
    return {n: np.array([d[n] for d in out]) for n in out[0]}

def study(designs):
    """Percent of R2 lost by each design against doubles, averaged over the coins."""
    with ProcessPoolExecutor(2) as pool: res = list(pool.map(losses, [(s, designs) for s in COINS]))
    r2 = lambda r, n: ev.r2(r[n], r["constant"]); return {label(d): round(100 * float(np.mean([1 - r2(r, label(d)) / r2(r, "differences") for r in res])), 3) for d in designs}

if __name__ == "__main__":
    design, table, start = dict(START), {}, study([START])[label(START)]; print(f"whole numbers with many bits, {label(START)}: {start:+.3f}% of R2 lost")
    for i, (k, values) in enumerate(CUTS.items()):
        lost = study([{**design, k: b} for b in values]); table[k] = {b: lost[label({**design, k: b})] for b in values}; allowed = BUDGET * (i + 1) / len(CUTS)
        design[k] = min([b for b, v in table[k].items() if v <= allowed], default=design[k])
        print(f"  {k}: " + "  ".join(f"{b} bits {v:+.3f}%" for b, v in table[k].items()) + f"   -> {design[k]}", flush=True)
    together = study([design])[label(design)]; print(f"all cuts together, {label(design)}: {together:+.3f}% of R2 lost")
    runlog.save("16_fixed_point", dict(month=MONTH, setting=SETTING, budget_percent=BUDGET, start=START), design=design, percent_of_r2_lost_together=together,
                percent_of_r2_lost_at_the_start=start, percent_of_r2_lost_one_cut_after_the_other=table)
