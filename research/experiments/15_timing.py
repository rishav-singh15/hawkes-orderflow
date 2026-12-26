"""How long from a trade to a new forecast? All engines of Part 2 next to the regression of Part 1, on the same day as in Part 1. And how long does the
likelihood network need, which has to play 32 possible futures before it can answer?

python research/experiments/15_timing.py          about twelve minutes; close other programs first
Every model is trained on August first. Before anything is timed, its C++ engine has to give the forecasts that Python gives.
The clock runs three times, and the fastest run counts. On a shared machine the networks took half as long again whenever the neighbours were busy, and noise
can only add time. The trees take four minutes, so they run once."""
import shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import yaml
sys.path.insert(0, str(Path(__file__).parent))
from hawkesflow import evaluate as ev, export as part1, runlog
from hawkesflow.data import ROOT, days, load_day, to_arrays
from neuralflow import contenders, damped, engine, export, neural, rivals
from neuralflow.arena import Month
machine = __import__("06_timing").machine

SYMBOL, DAY = "BTCUSDT", "2026-09-08"                                # the busiest Bitcoin day of September, 1.46 million trades
PICK = yaml.safe_load((ROOT / "research/neuralflow/settings.yaml").read_text())

def train(m):
    """{engine: its numbers}, and {engine: Python's forecasts for DAY}."""
    y, X = m.targets(), {}; want, w = {}, {}; stack = lambda x: np.vstack([x[d] for d in m.learn]); lines = m.learn + m.dates
    for name, s in (("differences", contenders.SETTINGS["damped"][0]), ("damped", PICK["damped"])):
        x = {d: damped.features(Z, s["ratios"]) for d, Z in damped.memories(m, m.all, s["powers"], s["fast"]).items()}; w[name] = ev.calibrate(stack(x), y); want[name] = ev.apply(w[name], x[DAY])
    x = {d: ev.imbalance(*Z) for d, Z in m.memories(m.all, (18, 22, 26)).items()}; w["regression"] = ev.calibrate(stack(x), y); want["regression"] = ev.apply(w["regression"], x[DAY])
    s = PICK["net"]; x = contenders.seen_by(m, s["inputs"]); p, f = rivals.train_net(stack(x), y, H=s["H"]); w["net"], want["net"] = export.net(p), f(x[DAY])
    s = PICK["trees"]; x = contenders.seen_by(m, s["inputs"]); p, f = rivals.train_trees(stack(x), y, s["leaves"], s["trees"]); w["trees"], want["trees"] = export.trees(p), f(x[DAY])
    seconds = lambda d: np.log1p(ev.step_counts(*m.tape(d)[:2], 1.0).T).astype(np.float32); s = PICK["gru"]
    p, f = rivals.train_gru(np.vstack([seconds(d) for d in m.learn]), np.concatenate([np.r_[m.tape(d)[2], np.float32(0)] for d in m.learn]), **s)
    w["gru"], want["gru"] = export.gru(p), f(np.vstack([seconds(m.all[m.all.index(DAY) - 1])[-rivals.WARM:], seconds(DAY)])[None])[0, :-1]
    p = neural.train([m.tape(d) for d in m.learn], "forecast", **PICK["neural"]); run = engine.Runner(p); w["neural"] = engine.flat(p)
    for d in m.all[m.all.index(DAY) - 1:m.all.index(DAY) + 1]: want["neural"] = run.day(*m.tape(d)[:2]) @ p["read"] + p["read0"]
    return w, want

if __name__ == "__main__":
    m = Month(SYMBOL, "2026-09", learn=31); m.dates = [d for d in m.dates if d <= DAY]; m.all = sorted({*m.learn, *m.dates}); w, want = train(m)
    before = m.all[m.all.index(DAY) - 1]; (t0, s0, _), (t1, s1, _) = m.tape(before), m.tape(DAY); got = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp); exe = export.program(PICK, tmp); w = {n: np.r_[0.0, x] for n, x in w.items()}
        for warm, names in ((rivals.WARM, ["gru"]), (3600, [n for n in w if n != "gru"])):    # the GRU remembers for hours, so here it has to start exactly where Python starts it
            late = t0 > ev.DAY - warm; got |= export.replay(exe, {n: w[n] for n in names}, np.r_[t0[late] - ev.DAY, t1], np.r_[s0[late], s1], tmp, warm=warm)
        apart = {n: float(np.sqrt(np.mean((got[n] - want[n])[720:] ** 2))) for n in w}
        print("C++ against Python, root of the mean squared difference:", {n: f"{x:.1e}" for n, x in apart.items()})
        part1.write_events(t1, s1, tmp / "events.bin"); pin = ["taskset", "-c", "1"] if shutil.which("taskset") else []; runs = {n: [] for n in w}
        for i in range(3):
            part1.write_weights({n: x for n, x in w.items() if i == 0 or n != "trees"}, tmp / "weights.txt")
            head, *rows = [line.split() for line in subprocess.run([*pin, exe, "bench", tmp / "weights.txt", tmp / "events.bin"], capture_output=True, text=True, check=True).stdout.splitlines()]
            for name, *x in rows: runs[name].append(dict(zip(head[1:], map(float, x))))
    table = {n: min(r, key=lambda x: x["latency"]) for n, r in runs.items()}
    run = engine.Runner(contenders.network(Month(SYMBOL, "2026-10", 0, True), "likelihood", 0, **PICK["neural"])); start = time.perf_counter(); run.day(t1, s1, 32); futures = 1e3 * (time.perf_counter() - start) / (ev.DAY / 5 - 1)
    info = machine() | dict(flags=" ".join(engine.flags())); print(info); print(f"32 futures of the likelihood network: {futures:.2f} ms per forecast"); print(f"{'':12s}" + "".join(f"{h:>12s}" for h in head[1:]))
    for n, r in table.items(): print(f"{n:12s}" + "".join(f"{v:12.2f}" for v in r.values()))
    runlog.save(f"15_timing_{info['system'].replace(' ', '_')}", dict(symbol=SYMBOL, day=DAY, trades=len(t1), repeats=15, settings=PICK, **info), difference_to_python=apart, ns_per_trade=table, latency_of_every_run={n: [x["latency"] for x in r] for n, r in runs.items()}, ms_for_32_futures=futures)
