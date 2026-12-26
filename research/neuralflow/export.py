"""Hands trained models over to engine/part2.cpp: each one as a flat list of numbers, in the order in which its load() reads them."""
import subprocess
import numpy as np
from hawkesflow import export as part1
from .engine import flags, flat as neural

join = lambda *parts: np.concatenate([np.asarray(x, float).ravel() for x in parts])

def net(p):
    return join(*(p[k] for k in ("mean", "unit", "line", "line0", "A", "a", "B", "b", "out")))

def gru(p):
    return join(*(p[f"{k}{i}"] for i in range(3) for k in "WUb"), p["read"], p["read0"])

def trees(trained):
    """scikit-learn keeps each tree as a table. Two of the names used here are private, so tests/test_part2.py checks the result."""
    line, model = trained; tables = [t.nodes for (t,) in model._predictors]; roots = np.r_[0, np.cumsum([len(n) for n in tables])[:-1]]; line = line.copy(); line[0] += model._baseline_prediction.item()
    rows = [np.where(n["is_leaf"][:, None], np.column_stack([-np.ones(len(n)), n["value"], 0 * n["value"], 0 * n["value"]]), np.column_stack([n["feature_idx"], n["num_threshold"], n["left"], n["right"]])) for n in tables]
    return join(line, len(roots), sum(map(len, tables)), roots, *rows)

def sizes(pick):
    """The sizes that part2.cpp has to know when it is compiled."""
    memory = lambda s: "Memory<8, 11, 14, 17, 20, 23, 26>" if s["inputs"] == "plain" else "DampedMemory<18, 19, 21, 23, 26>"
    d = pick["damped"]; numbers = ", ".join(map(str, [d["fast"], *d["powers"]]))
    return [f"-DDAMPED={'DampedBoth' if d['ratios'] else 'DampedDifference'}<{numbers}>", f"-DNET=SmallNet<{pick['net']['H']}, {memory(pick['net'])}>", f"-DTREES=Trees<{memory(pick['trees'])}>",
            f"-DGRU=Gru<{pick['gru']['D']}>", f"-DNEURAL=NeuralHawkes<{pick['neural']['D']}>"]

def program(pick, tmp, *extra):
    exe = tmp / "part2"; subprocess.run(["c++", *flags(), *sizes(pick), *extra, str(part1.ROOT / "engine/part2.cpp"), "-o", str(exe)], check=True); return exe

def replay(exe, weights, t, side, tmp, h=5.0, warm=3600.0):
    """Every engine over one day of trades. Gives {engine: forecast at the end of every step}.
    weights: {engine: [burst gap in microseconds, then its numbers]}.   t: seconds since midnight, the trades of the last hour before it included."""
    part1.write_weights(weights, tmp / "weights.txt"); part1.write_events(t, side, tmp / "events.bin", h, warm)
    names = subprocess.run([exe, "replay", tmp / "weights.txt", tmp / "events.bin", tmp / "out.bin"], capture_output=True, text=True, check=True).stdout.split()
    return dict(zip(names, np.fromfile(tmp / "out.bin").reshape(len(names), -1)))
