"""The classic Hawkes model, trained for the forecast instead of the likelihood. Same formula, same parameters, other goal."""
import numpy as np
from scipy.optimize import minimize
from hawkesflow.evaluate import calibrate, imbalance
from hawkesflow.model import betas_for, branching_ratio, forecast_weights

def unpack(u, betas):
    return dict(mu=u[:2], A=u[2:].reshape(2, -1), betas=betas)

def signal(p, memories, h=5.0):
    """What the model expects of the next h seconds: (buys - sells) / (buys + sells). memories: steps x 2K fading counts, buys first."""
    c, W = forecast_weights(p, h); return imbalance(*(c + memories * np.tile(p["betas"], 2) @ W.T).T)

def fit_forecast(memories, y, powers, A, rate, h=5.0, steps=300):
    """The (mu, alpha) >= 0 whose signal gives the best straight-line forecast of y, by squared error.

    A: the likelihood's answer.   rate: events per second and side.
    The market explodes when one trade sets off more than one other on average. That point is a wall here, and the best answers often lie close to
    it, so a search can get stuck. It starts twice, from a fifth of A and from weights that are the same for all memories, and the better answer
    counts. With one start, the model lost 40% of its score on some days."""
    betas, K = betas_for(powers), len(powers); D = np.column_stack([np.ones(len(memories)), memories * np.tile(betas, 2)])
    even = np.kron([[0.4, 0.05], [0.05, 0.4]], np.full(K, 1 / K)); starts = [np.r_[0.8 * rate, 0.8 * rate, 0.2 * A.ravel()], np.r_[0.5 * rate, 0.5 * rate, even.ravel()]]
    maps = lambda u: np.column_stack(forecast_weights(unpack(u, betas), h))              # 2 x (1 + 2K): constant and weights
    def loss(v, u0):
        u = v * u0
        if branching_ratio(unpack(u, betas)["A"]) >= 1: return 1e3, np.zeros_like(u)
        M = maps(u); N = D @ M.T; total = N.sum(1); S = np.maximum(total, 1.0); s = (N[:, 0] - N[:, 1]) / S
        a, b = calibrate(s, y); r = y - a - b * s                                        # the straight line is part of the goal
        shrink = s / S * (total > 1.0); dM = (np.column_stack([1 / S - shrink, -1 / S - shrink]) * (-2 * b * r)[:, None]).T @ D
        e = 1e-5 * u0; g = [((maps(u + e * i) - M) / e[k] * dM).sum() for k, i in enumerate(np.eye(len(u)))]
        return r @ r / len(y), np.array(g) * u0 / len(y)
    found = []
    for u0 in starts:
        u0 = np.maximum(u0, 1e-3); best = minimize(loss, np.ones(len(u0)), args=(u0,), jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(u0), options=dict(maxiter=steps, ftol=1e-10))
        found.append((float(best.fun), best.x * u0))
    mse, u = min(found, key=lambda f: f[0]); return unpack(u, betas) | dict(mse=mse)
