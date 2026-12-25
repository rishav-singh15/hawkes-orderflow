"""Does the hardware function give exactly the answers of the reference engine on real trades? The busiest September day of each coin.

python research/experiments/10_hardware_check.py          a few minutes. Compiles hls/forecast.cpp, see hls/csim.sh"""
import re, subprocess, tempfile
from pathlib import Path
from hawkesflow import export, final, runlog
from hawkesflow.data import ROOT, days, load_day, to_arrays

BUSIEST = {"BTCUSDT": "2026-09-08", "ETHUSDT": "2026-09-11"}

def check(symbol, day, tmp):
    cfg = final.settings(); n = cfg["days_of_history"]
    (_, weights, _), = final.weights_by_day(symbol, days("2026-08-01", day)[-n - 1:], n)
    export.write_weights(export.add_chosen(weights, cfg), tmp / "weights.txt")
    export.write_events(*to_arrays(load_day(symbol, day), day), tmp / "events.bin")
    said = subprocess.run(["bash", str(ROOT / "hls/csim.sh"), str(tmp / "weights.txt"), str(tmp / "events.bin")], capture_output=True, text=True).stdout
    print(symbol, day, said.strip()); trades, differ = map(int, re.findall(r"\d+", said))
    return dict(day=day, trades=trades, outputs_that_differ=differ)

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp: found = {s: check(s, d, Path(tmp)) for s, d in BUSIEST.items()}
    runlog.save("10_hardware_check", dict(design="hls/forecast.hpp", compared_with="FixedMultiSpeed in engine/fixed.hpp"), by_coin=found)
