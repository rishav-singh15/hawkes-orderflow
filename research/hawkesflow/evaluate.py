"""Targets, features, scoring and the test statistic. Every model goes through this file, so none gets special treatment."""
from collections import deque
from datetime import date, timedelta
import numpy as np
from .data import days, load_day, splits, to_arrays
from .model import betas_for, states_at

DAY = 86_400.0                                         # seconds. Crypto trades round the clock, so a day is a full day

def counts(t, side, a, b):
    """Buys and sells in (a, b]."""
    return np.array([np.searchsorted(t[side == i], b, "right") - np.searchsorted(t[side == i], a, "right") for i in (0, 1)])

def imbalance(buys, sells):
    """(buys - sells) / (buys + sells), dividing by at least one event.

    With whole counts this gives the usual number, and 0 when nothing trades. For fading memories the floor
    of one event stops a stale crumb of a trade from being blown up to +1 or -1, and it keeps the division
    well behaved in fixed point. On the pilot days the size of the floor did not change any score."""
    return (buys - sells) / np.maximum(buys + sells, 1.0)

def step_counts(t, side, h):
    """Buys and sells in each step of the day. The -1 keeps a trade at exactly midnight in the first step."""
    edges = np.arange(round(DAY / h) + 1) * h
    return counts(t, side, np.r_[-1.0, edges[1:-1]], edges[1:])

class Day:
    """One UTC day cut into steps of h seconds. At the end of each step a model may look at the counts so far
    and at `Z`, the fading memories. It is scored on `y`, the imbalance of the step that comes next."""
    def __init__(self, name, t, side, h, powers, s0, before):
        b = betas_for(powers); K = len(powers)
        S = states_at(t, side, np.arange(1, round(DAY / h) + 1) * h, b, s0)
        self.date, self.h, self.powers, self.s0, self.s_end = name, h, tuple(powers), s0, S[-1].reshape(2, K)
        self.Z = (S[:-1] / np.tile(b, 2)).reshape(-1, 2, K)              # in events: a fresh trade counts 1
        self.steps = step_counts(t, side, h)
        self.last, self.y = self.steps[:, :-1], imbalance(*self.steps[:, 1:])
        self.before = before                                             # the last few steps of yesterday, for lags
        self.fits = {}                                                   # Hawkes parameters fitted on this day

    def memory(self, powers):
        """The memories at the chosen half-lives, buys and sells: shape (2, steps, K)."""
        return self.Z[:, :, [self.powers.index(p) for p in powers]].transpose(1, 0, 2)

def walk(symbol, dates, h, powers, unlock=False, each=None, change=None):
    """Go through consecutive days in order. The memory is carried over midnight, never reset.
    `each(day, t, side)` runs while the day's events are still in memory; that is where Hawkes fits happen.
    `change(t, side)` can alter the events the models see. The target always comes from the real ones."""
    s, before = np.zeros((2, len(powers))), np.zeros((2, 60))
    for name in dates:
        t, side = real = to_arrays(load_day(symbol, name, unlock), name)
        if change: t, side = change(t, side)
        day = Day(name, t, side, h, powers, s, before); s, before = day.s_end, day.steps[:, -60:]
        if change: day.y = imbalance(*step_counts(*real, h)[:, 1:])
        if each: each(day, t, side)
        yield day

def period(part, warm=15):
    """The dates of a split, plus the `warm` days before it to learn from. Scoring starts at index `warm`.

    Nothing comes right before the develop months, so there the first `warm` days are given up instead."""
    lo, hi = splits()[part]
    start = date.fromisoformat(str(lo)) - timedelta(0 if part == "develop" else warm)
    return days(start, hi), warm

def calibrate(signal, y):
    """The same straight-line map for every model, fitted on past data only. With several columns it is a
    plain regression. Solved through the small matrix M'M, which is 10 times faster on a week of steps."""
    M = np.column_stack([np.ones(len(y)), signal])
    return np.linalg.lstsq(M.T @ M, M.T @ y, rcond=None)[0]

def apply(w, signal):
    return np.column_stack([np.ones(len(signal)), signal]) @ w

def rolling(days, models, n_past, first):
    """Score every model day by day, from day number `first` on. For each day it learns from the n_past days before it.

    A model hands back pieces: which steps of today a piece covers, and a function that turns any day into
    signals. The straight line is fitted on what that same function says about the past days. (My first version
    used the signals given at the time instead. A refit changes the scale of a signal, so the line no longer
    matched and one model scored -3.7.)

    `days` can be a generator. Only the last n_past days stay in memory, so months of data fit on a laptop."""
    past, out = deque(maxlen=n_past), {name: dict(loss=[], loss0=[], hits=[]) for name in models}
    for i, today in enumerate(days):
        if i >= first:
            y_past, y = np.concatenate([d.y for d in past]), today.y
            for name, model in models.items():
                f = np.empty(len(y))
                for steps, signal, _ in model(list(past), today):
                    f[steps] = apply(calibrate(np.concatenate([signal(d) for d in past]), y_past), signal(today)[steps])
                r = out[name]
                r["loss"].append(float(((y - f) ** 2).sum()))
                r["loss0"].append(float(((y - y_past.mean()) ** 2).sum()))              # B0, the constant forecast
                r["hits"].append([int(x.sum()) for x in ((f > 0) & (y > 0), y > 0, (f <= 0) & (y < 0), y < 0)])
        past.append(today)
    return {name: {k: np.array(v) for k, v in r.items()} for name, r in out.items()}

def r2(loss, loss0):
    """Out-of-sample R^2 from per-day sums of squared error; loss0 is the constant forecast."""
    return float(1.0 - np.sum(loss) / np.sum(loss0))

def balanced_accuracy(hits):
    """Average of the hit rates on up steps and on down steps. A model that always says 'buy' gets 0.5."""
    up, n_up, down, n_down = np.sum(hits, axis=0)
    return float((up / n_up + down / n_down) / 2)

def bootstrap_r2_gap(loss_a, loss_b, loss0, block=5, reps=10_000, seed=0):
    """R2(a) - R2(b), its 95% interval and a two-sided p-value, resampling blocks of consecutive days."""
    loss_a, loss_b, loss0 = map(np.asarray, (loss_a, loss_b, loss0))
    n = len(loss0); rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(reps, int(np.ceil(n / block))))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    gap = (loss_b[idx].sum(1) - loss_a[idx].sum(1)) / loss0[idx].sum(1)
    p = 2 * min((gap <= 0).sum() + 1, (gap >= 0).sum() + 1) / (reps + 1)
    return float((loss_b.sum() - loss_a.sum()) / loss0.sum()), np.percentile(gap, [2.5, 97.5]).tolist(), float(min(p, 1.0))
