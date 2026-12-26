"""The damped regression: what the networks know, written as a formula. (How I found it: report/log.md, entry 19.)

Part 1 counts every trade once, or every burst once. The networks do something in between, and they look at one thing more:

1. A trade says less when its own side has just traded. The second one counts 1/2, the third 1/3, and so on:
       weight = 1 / (1 + r),   r = trades of the same side just before, fading with a half-life of about a quarter of a second
2. An imbalance says more when more trades stand behind it. So the forecast is a straight line in the differences of the fading memories as
   well as in their ratios. With the differences alone, the only division left is the one in the weight."""
import numpy as np
from numba import njit
from hawkesflow.evaluate import DAY, imbalance
from hawkesflow.model import betas_for

@njit
def states(t, side, grid, betas, fast, z, r, push=1.0):
    """The memories at every grid time.   z: (2, K), fading sums of weights.   r: (2,), the trades just before. Both are carried on.
    push: what a trade adds to r. The model uses 1. Experiment 12 also tries what the likelihood would choose."""
    z, r = z.copy(), r.copy(); out = np.empty((len(grid), 2, len(betas))); last = 0.0; i = 0
    for g in range(len(grid)):
        while i < len(t) and t[i] <= grid[g]:
            r *= np.exp(-fast * (t[i] - last)); z *= np.exp(-betas * (t[i] - last)); last = t[i]
            z[side[i]] += 1.0 / (1.0 + r[side[i]]); r[side[i]] += push; i += 1
        out[g] = z * np.exp(-betas * (grid[g] - last))
    return out, z * np.exp(-betas * (grid[-1] - last)), r * np.exp(-fast * (grid[-1] - last))

def memories(month, dates, powers, fast, h=5.0):
    """{date: (2, steps, K)} for consecutive dates. The first day starts empty."""
    z, r, out = np.zeros((2, len(powers))), np.zeros(2), {}; grid = h * np.arange(1, round(DAY / h) + 1)      # the last one is midnight
    for d in dates:
        t, side, _ = month.tape(d); Z, z, r = states(t, side.astype(np.int64), grid, betas_for(powers), betas_for((fast,))[0], z, r); out[d] = Z[:-1].transpose(1, 0, 2)
    return out

def features(Z, ratios=True):
    """What the straight line sees: the differences, and with `ratios` the imbalances too."""
    difference = Z[0] - Z[1]; return np.hstack([imbalance(*Z), difference]) if ratios else difference
