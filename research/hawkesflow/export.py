"""Hand the fitted models and a stream of trades to the C++ engines."""
import subprocess
import numpy as np
from .data import ROOT
from .evaluate import calibrate
from .forecasters import LADDER
from .model import forecast_weights

FLAGS = ["-O3", "-std=c++17"]

DEFAULTS = dict(B2=dict(model="B2:22"), B3=dict(model="B3:32"), b4=dict(model="B4:3"), hawkes=dict(model="H2:4"))

def compile_engine(source, out, cfg=DEFAULTS, *extra):
    """Build one of the programs in engine/, with the settings that have to be known at compile time."""
    number = lambda f: int(cfg[f]["model"].partition(":")[2]); speeds = lambda f: ",".join(map(str, LADDER[number(f)]))
    chosen = dict(B2_HALF_LIFE=number("B2"), B3_LAGS=number("B3"), B4_SPEEDS=speeds("b4"), HAWKES_SPEEDS=speeds("hawkes"))
    subprocess.run(["c++", *FLAGS, *(f"-D{k}={v}" for k, v in chosen.items()), *extra, str(ROOT / "engine" / source), "-o", str(out)], check=True)
    return out

def add_chosen(weights, cfg=DEFAULTS):
    """The whole-number engines read the two chosen models under the names "b4" and "hawkes"."""
    return weights | {f: weights[cfg[f]["model"].replace("H3", "H2")] for f in ("b4", "hawkes")}

def engine_weights(models, gap_ms, past, today):
    """What each engine needs to forecast `today`: the burst gap in microseconds, then the numbers in the order
    of load() in engine.hpp. `gap_ms` maps a model name to its burst gap."""
    y = np.concatenate([d.y for d in past]); out = {}
    for name, model in models.items():
        (_, signal, w), = model(past, today)                                    # models with one piece per day
        line = calibrate(np.concatenate([signal(d) for d in past]), y)
        if name[:2] == "B4":
            x = np.r_[line[0] + line[1] * w[0], line[1] * w[1:]]                # the line melts into the regression
        elif name[:2] == "B3":
            lags = (len(w) - 1) // 2
            newest_first = np.r_[0, 1 + np.arange(lags)[::-1], 1 + lags + np.arange(lags)[::-1]]
            x = np.r_[line, w[newest_first].T.ravel()]
        elif isinstance(w, dict):
            c, W = forecast_weights(w, today.h)
            W = W * np.tile(w["betas"], 2)                                      # the engine adds 1 per trade, Python adds beta
            x = np.r_[line, np.column_stack([c, W]).ravel()]
        else:
            x = line
        out[name if name[:2] in ("B4", "H1", "H2") else name[:2]] = np.r_[round(gap_ms[name] * 1000), x]
    return out

def write_weights(weights, path):
    path.write_text("".join(f"{name} {' '.join(f'{x:.17g}' for x in w)}\n" for name, w in weights.items()))

def write_events(t, side, path, h=None, warm=0.0):
    """Pairs of (microseconds since the last line, what): 0 buy, 1 sell and, if h is given, 2 at the end of each step.
    t is in seconds since midnight. With `warm`, trades from before midnight fill the memories first, unscored."""
    us = np.round(np.asarray(t) * 1e6).astype(np.int64); what = np.asarray(side).astype(np.int64); start = -round(warm * 1e6)
    if h:
        ticks = np.arange(1, round(86_400 / h)) * round(h * 1e6)
        us, what = np.r_[us, ticks], np.r_[what, np.full(len(ticks), 2)]
        order = np.lexsort((what == 2, us)); us, what = us[order], what[order]  # a trade at the very end still counts
    np.column_stack([np.diff(us, prepend=start), what]).astype(np.uint32).tofile(path)

def replay(exe, weights, t, side, tmp, cfg=DEFAULTS, h=5.0, warm=600.0):
    """Run the compiled engines over one day. Gives {engine name: forecast at the end of every step}."""
    write_weights(add_chosen(weights, cfg), tmp / "weights.txt"); write_events(t, side, tmp / "events.bin", h, warm)
    r = subprocess.run([exe, tmp / "weights.txt", tmp / "events.bin", tmp / "out.bin"], capture_output=True, text=True, check=True)
    names = r.stdout.split()
    return dict(zip(names, np.fromfile(tmp / "out.bin").reshape(len(names), -1)))
