"""A first look on four pilot days: learn on one day, score the next. Never quoted as a result.

python research/experiments/00_pilot.py             saves results/00_pilot.json
python research/experiments/00_pilot.py --check     runs it again and compares, to see that your machine agrees"""
import sys
from hawkesflow import data, evaluate as ev, forecasters as fc, runlog
from hawkesflow.fits import Fitter
from hawkesflow.model import HALF_LIVES as G

MODELS = {"B1 last window": fc.b1, "B2 moving rate, 1.05 s": fc.b2(20), "B4 multi-speed regression": fc.b4(G),
          "H2 Hawkes, five speeds": fc.hawkes("H2", G), "H2, bursts under 10 ms merged": fc.hawkes("H2", G)}

def score(names, gap):
    days = ev.walk("BTCUSDT", data.days("2026-06-01", "2026-06-04"), 5.0, G, change=data.merge_bursts(gap),
                   each=Fitter("BTCUSDT", {"H2": G}, tag=f"-burst{gap}ms" if gap else ""))
    r = ev.rolling(days, {n: MODELS[n] for n in names}, 1, 1)
    return {n: round(ev.r2(x["loss"], x["loss0"]), 5) for n, x in r.items()}

*plain, merged = MODELS
r2 = score(plain, 0) | score([merged], 10)
print(*(f"{n:30s} R2 {v:.4f}" for n, v in r2.items()), sep="\n")
if "--check" in sys.argv:
    worst = max(abs(v - r2[n]) for n, v in runlog.load("00_pilot")["r2"].items())
    print(f"\nlargest difference from the stored run: {worst:.5f}")
    sys.exit("This does not match. Please open an issue with your system and Python version." if worst > 5e-4 else 0)
runlog.save("00_pilot", dict(symbol="BTCUSDT", days="2026-06-01 to 2026-06-04", learn="one day", scored_days=3), r2=r2)
