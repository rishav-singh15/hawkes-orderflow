"""How long from a trade to a new forecast? Every engine, on one real validation day, in the order the trades came.

python research/experiments/06_timing.py          about a minute; close other programs first"""
import platform, shutil, subprocess, tempfile
from pathlib import Path
from hawkesflow import export, final, runlog
from hawkesflow.data import days, load_day, to_arrays

SYMBOL, DAY = "BTCUSDT", "2026-09-08"               # the busiest BTC validation day, 1.46 million events

def machine():
    read = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout.strip()
    if platform.system() == "Darwin": cpu = read("sysctl", "-n", "machdep.cpu.brand_string")
    else: cpu = next((x.split(":")[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")), "unknown")
    return dict(cpu=cpu, system=f"{platform.system()} {platform.machine()}", compiler=read("c++", "--version").splitlines()[0], flags=" ".join(export.FLAGS))

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        tmp, cfg = Path(tmp), final.settings(); n = cfg["days_of_history"]
        exe = export.compile_engine("bench.cpp", tmp / "bench", cfg)
        (_, weights, _), = final.weights_by_day(SYMBOL, days("2026-08-01", DAY)[-n - 1:], n)
        export.write_weights(weights, tmp / "w.txt")
        t, side = to_arrays(load_day(SYMBOL, DAY), DAY); export.write_events(t, side, tmp / "e.bin")
        pin = ["taskset", "-c", "1"] if shutil.which("taskset") else []                 # one fixed core, where the system allows it
        text = subprocess.run([*pin, exe, tmp / "w.txt", tmp / "e.bin"], capture_output=True, text=True, check=True).stdout
    head, *rows = [line.split() for line in text.splitlines()]
    table = {r[0]: dict(zip(head[1:], map(float, r[1:]))) for r in rows}
    m = machine(); print(m); print(f"{'':6s}" + "".join(f"{h:>12s}" for h in head[1:]))
    for n, r in table.items(): print(f"{n:6s}" + "".join(f"{v:12.2f}" for v in r.values()))
    runlog.save(f"06_timing_{platform.system()}_{platform.machine()}", dict(symbol=SYMBOL, day=DAY, trades=len(t), repeats=15, pinned_to_one_core=bool(pin), **m), ns_per_trade=table)
