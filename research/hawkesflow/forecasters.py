"""The models. Each is a function (past, today) -> list of (steps of today, signal function, learned weights).

It may learn from the days in `past`. From `today` it may use only what was known at each step.
B0, the constant, lives inside evaluate.rolling, because it is what R^2 is measured against."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from .evaluate import apply, calibrate, imbalance
from .model import forecast_weights

ALL = slice(None)

# The ladder of growing complexity, as powers of two in microseconds. The memories are a factor of 16 apart, and the
# rungs add them in this order: 4 s, 67 s, 0.26 s, 16 ms, 1 ms. Rung 7 is a finer mesh over the same range.
LADDER = {1: (22,), 2: (22, 26), 3: (18, 22, 26), 4: (14, 18, 22, 26), 5: (10, 14, 18, 22, 26), 7: (8, 11, 14, 17, 20, 23, 26)}

def b1(past, today):
    """Last window: the next step will look like the one that just ended."""
    return [(ALL, lambda d: imbalance(*d.last), None)]

def b2(power):
    """Moving rate: recent buys against recent sells, old trades fading with one half-life."""
    return lambda past, today: [(ALL, lambda d: imbalance(*d.memory([power])[:, :, 0]), None)]

def b3(lags):
    """VAR: next step's buys and sells, each a linear mix of the last few steps' buys and sells."""
    def lagged(d):
        C = np.hstack([d.before, d.last])[:, d.before.shape[1] + 1 - lags:].astype(float)
        return np.hstack(sliding_window_view(C, lags, axis=1))
    def model(past, today):
        w = calibrate(np.vstack([lagged(d) for d in past]), np.hstack([d.steps[:, 1:] for d in past]).T)
        return [(ALL, lambda d: imbalance(*np.maximum(apply(w, lagged(d)), 0.0).T), w)]
    return model

def b4(powers):
    """Multi-speed regression: the imbalance at several half-lives, combined by least squares.

    On the same rung and with the same burst gap it reads exactly the memories that H2 reads. So if H2 beats it
    there, the gain comes from the Hawkes structure and not from having several speeds."""
    features = lambda d: imbalance(*d.memory(powers))
    def model(past, today):
        w = calibrate(np.vstack([features(d) for d in past]), np.concatenate([d.y for d in past]))
        return [(ALL, lambda d: apply(w, features(d)), w)]
    return model

def expected_counts(p, powers, d):
    """Expected buys and sells over the next step, from the Hawkes forecast formula. Shape (2, steps)."""
    c, W = forecast_weights(p, d.h)
    x = np.hstack(d.memory(powers)) * np.tile(p["betas"], 2)
    return (c + x @ W.T).T

def hawkes(name, powers):
    """H1 and H2: parameters fitted on yesterday, used unchanged all of today."""
    return lambda past, today: [(ALL, lambda d: imbalance(*expected_counts(past[-1].fits[name], powers, d)), past[-1].fits[name])]

def hawkes_hourly(name, powers):
    """H3: refitted at every full hour on the last few hours, so the base rate can follow the market."""
    def model(past, today):
        n = round(3600 / today.h)                                  # forecast i is made at time (i + 1) * h
        return [(slice(max(k * n - 1, 0), (k + 1) * n - 1), lambda d, p=p: imbalance(*expected_counts(p, powers, d)), p)
                for k, p in enumerate(today.fits[name])]
    return model

def family(name):
    """B1, B2, B3, B4, or H for every kind of Hawkes model."""
    return "H" if name[0] == "H" else name[:2]

def build(name):
    """The model for a short name: B1, B2:22 (half-life), B3:32 (lags), B4:5, H1:1, H2:5, H3:5 (rung of the ladder).
    B4*:4 is the same regression as B4:4. The star only says that it is run on the Hawkes model's own memories."""
    kind, _, x = name.replace("*", "").partition(":"); x = int(x or 0)
    if kind == "B1": return b1
    if kind == "B2": return b2(x)
    if kind == "B3": return b3(x)
    if kind == "B4": return b4(LADDER[x])
    return hawkes_hourly(name, LADDER[x]) if kind == "H3" else hawkes(name, LADDER[x])

def fits_needed(names, hours=24):
    """What the Fitter has to do for these models."""
    rung = lambda n: LADDER[int(n.partition(":")[2])]
    return dict(daily={n: rung(n) for n in names if n[:2] in ("H1", "H2")}, hourly={n: (rung(n), hours) for n in names if n[:2] == "H3"})
