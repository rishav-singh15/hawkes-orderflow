"""Buy/sell Hawkes process with K exponentials: likelihood, fit, simulation, forecast.

A half-life is written as a power of two in microseconds, so 20 means 2**20 us = 1.05 s. That keeps the
decay chip-friendly: 2**(-dt / 2**20) is a bit shift and a table lookup. Fixing the half-lives also makes
the log-likelihood concave, so there is one best answer and no need for random restarts."""
import numpy as np
from numba import njit
from scipy.linalg import expm

def betas_for(powers):
    return np.log(2) / (2.0 ** np.asarray(powers) * 1e-6)       # decay rates per second

HALF_LIVES = (8, 12, 16, 20, 24)                                # 0.26 ms, 4.1 ms, 66 ms, 1.05 s, 16.8 s
BETAS = betas_for(HALF_LIVES)

@njit
def event_states(t, side, betas, s0):
    """State S[j,k] just BEFORE each event, plus the final state. t in seconds, side 0=buy 1=sell."""
    n, K = len(t), len(betas)
    X = np.empty((n, 2 * K)); s = s0.copy(); prev = 0.0
    for i in range(n):
        dt = t[i] - prev; prev = t[i]
        for j in range(2):
            for k in range(K):
                s[j, k] *= np.exp(-betas[k] * dt)
                X[i, j * K + k] = s[j, k]
        for k in range(K):
            s[side[i], k] += betas[k]
    return X, s

@njit
def states_at(t, side, grid, betas, s0):
    """State at each grid time, using only events with time <= grid time."""
    K = len(betas); s = s0.copy(); out = np.empty((len(grid), 2 * K)); prev = 0.0; i = 0
    for g in range(len(grid)):
        while i < len(t) and t[i] <= grid[g]:
            for j in range(2):
                for k in range(K): s[j, k] *= np.exp(-betas[k] * (t[i] - prev))
            for k in range(K): s[side[i], k] += betas[k]
            prev = t[i]; i += 1
        for j in range(2):
            for k in range(K): out[g, j * K + k] = s[j, k] * np.exp(-betas[k] * (grid[g] - prev))
    return out

def fit_side(X, is_i, T, comp, x0=None):
    """Best (mu, alpha_1 .. alpha_2K) >= 0 for one side, by Newton's method.

    The log-likelihood is concave, so we are done exactly when the slope is zero for every weight above zero,
    and points below zero for every weight sitting at zero. The loop checks that itself. An earlier version
    used scipy's L-BFGS-B, which sometimes said "converged" far from the top and once turned pure random
    trades into a branching ratio of 0.33."""
    R = np.column_stack([np.ones(is_i.sum()), X[is_i]]); n, m = R.shape
    scale = n / np.maximum(np.r_[T, comp], 1e-9); Z = R * scale          # in these units every weight costs n
    u = np.full(m, 1.0 / m) if x0 is None else x0 / scale
    def loss(u):
        with np.errstate(divide="ignore"):
            return n * u.sum() - np.log(Z @ u).sum()
    for _ in range(200):
        Q = Z / (Z @ u)[:, None]; g = n - Q.sum(0)
        free = (u > 1e-10) | (g < 0)
        if np.abs(g[free]).max() < 1e-6 * n:
            return u * scale, -loss(u)
        step = -u.copy()                                                 # weights that want to go below zero go to zero
        step[free] = -np.linalg.solve(Q[:, free].T @ Q[:, free] + 1e-9 * n * np.eye(free.sum()), g[free])
        now, size = loss(u), 1.0
        while loss(np.maximum(u + size * step, 0.0)) > now and size > 1e-12: size /= 2
        u = np.maximum(u + size * step, 0.0)
    raise RuntimeError("the Hawkes fit did not converge")

def exposure(t, side, T, betas, s0):
    """What the likelihood needs: the state before each event, and the exact integral of each state over [0, T].

    My college version replaced that integral by the event count and restarted the state at zero in every
    window. The two terms with s0 and s_end are what was missing."""
    X, s = event_states(t, side, betas, s0)
    s_end = s * np.exp(-betas * (T - t[-1]))
    N = np.bincount(side, minlength=2)[:, None]
    return X, ((s0 - s_end) / betas + N).ravel()

def fit(t, side, T, betas=BETAS, s0=None):
    s0 = np.zeros((2, len(betas))) if s0 is None else s0
    X, comp = exposure(t, side, T, betas, s0)
    th, ll = zip(*(fit_side(X, side == i, T, comp) for i in range(2)))
    th = np.array(th)
    return dict(mu=th[:, 0], A=th[:, 1:], ll=sum(ll), betas=betas)

def loglik(p, t, side, T, s0):
    """Log-likelihood of events the model was not fitted on."""
    X, comp = exposure(t, side, T, p["betas"], s0)
    return sum(np.log(p["mu"][i] + X[side == i] @ p["A"][i]).sum() - p["mu"][i] * T - comp @ p["A"][i] for i in (0, 1))

def fit_windows(t, side, betas, s0, ends, width):
    """Refit on a sliding window: for each end time, use only the events in (end - width, end]."""
    X, _ = event_states(t, side, betas, s0)
    starts = np.maximum(np.asarray(ends) - width, 0.0)
    edges = np.unique([*starts, *ends])
    S = dict(zip(edges, states_at(t, side, edges, betas, s0)))
    out = []; th = [None, None]
    for a, b in zip(starts, ends):
        w = slice(*np.searchsorted(t, [a, b], "right"))
        N = np.bincount(side[w], minlength=2)
        comp = (S[a] - S[b]) / np.tile(betas, 2) + np.repeat(N, len(betas))
        th = [fit_side(X[w], side[w] == i, b - a, comp, th[i])[0] for i in (0, 1)]   # start from the last answer
        out.append(dict(mu=np.array([th[0][0], th[1][0]]), A=np.array([th[0][1:], th[1][1:]]), betas=betas))
    return out

def branching_matrix(A):
    """G[i,j]: how many extra side-i events one side-j event causes on average."""
    return A.reshape(2, 2, -1).sum(axis=2)

def branching_ratio(A):
    """Largest eigenvalue of the branching matrix. Below 1 the process is stable."""
    return float(np.abs(np.linalg.eigvals(branching_matrix(A))).max())

def forecast_weights(p, h):
    """E[buys, sells in (t, t+h] | state x] = c + W @ x"""
    K = len(p["betas"]); B = np.tile(p["betas"], 2)
    L = np.zeros((2 * K, 2)); L[:K, 0] = p["betas"]; L[K:, 1] = p["betas"]
    M = -np.diag(B) + L @ p["A"]; b = L @ p["mu"]; m = 2 * K
    Q = np.zeros((2 * m + 1, 2 * m + 1))               # stack x, integral of x, and constant
    Q[:m, :m] = M; Q[:m, -1] = b; Q[m:2*m, :m] = np.eye(m)
    E = expm(Q * h)
    return p["mu"] * h + p["A"] @ E[m:2*m, -1], p["A"] @ E[m:2*m, :m]

@njit
def simulate(mu, A, betas, T, seed, s0):
    """Ogata thinning. Between events the intensity only falls, so its current value is a safe upper bound."""
    np.random.seed(seed); K = len(betas); s = s0.copy(); t = 0.0; ts = []; sd = []
    while True:
        l0 = mu[0]; l1 = mu[1]
        for j in range(2):
            for k in range(K):
                l0 += A[0, j*K+k] * s[j, k]; l1 += A[1, j*K+k] * s[j, k]
        ub = l0 + l1; w = np.random.exponential(1 / ub); t += w
        if t > T: break
        for j in range(2):
            for k in range(K): s[j, k] *= np.exp(-betas[k] * w)
        l0 = mu[0]; l1 = mu[1]
        for j in range(2):
            for k in range(K):
                l0 += A[0, j*K+k] * s[j, k]; l1 += A[1, j*K+k] * s[j, k]
        u = np.random.random() * ub
        if u < l0 + l1:
            i = 0 if u < l0 else 1
            ts.append(t); sd.append(i)
            for k in range(K): s[i, k] += betas[k]
    return np.array(ts), np.array(sd)

def rescaled_gaps(p, t, side, i, s0=None):
    """Time-rescaling: for a correct model these gaps are independent Exp(1)."""
    K = len(p["betas"]); s0 = np.zeros((2, K)) if s0 is None else s0
    X, _ = event_states(t, side, p["betas"], s0)
    before = np.stack([np.cumsum(side == j) - (side == j) for j in range(2)], axis=1)
    integral = (s0.ravel() - X) / np.tile(p["betas"], 2) + np.repeat(before, K, axis=1)
    comp = p["mu"][i] * t + integral @ p["A"][i]
    return np.diff(comp[side == i])
