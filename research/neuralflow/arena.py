"""One coin, one month: the trades, and the scoring that all models share.

A network is trained once per month, on the 62 days before it. The straight-line models learn from the last 7 days, every day anew, as in
Part 1. All of them end in hawkesflow.evaluate, with the same target, the same final straight line and the same score."""
import os
from datetime import date, timedelta
import numpy as np
from hawkesflow import evaluate as ev
from hawkesflow.data import days, load_day, merge_bursts, to_arrays
from hawkesflow.forecasters import ALL, LADDER

PAST, LEARN = 7, 62                                                  # days for the straight line, days for a network

class Month:
    """`learn`: the days to train on.   `dates`: the days to forecast, and the PAST days before them, which only teach the straight line.
    With `gap_ms`, bursts count once for the models. The target always counts every trade."""
    def __init__(self, symbol, name, gap_ms=0, unlock=False, learn=LEARN):
        first = date.fromisoformat(name + "-01"); last = (first + timedelta(32)).replace(day=1) - timedelta(1)
        back = lambda n: (first - timedelta(n)).isoformat()
        self.symbol, self.name, self.gap_ms, self.unlock, self.merge = symbol, name, gap_ms, unlock, merge_bursts(gap_ms)
        self.learn, self.dates, self.tapes = days(back(learn), back(1)), days(back(PAST), last), {}
        self.kept = {}                                               # inputs of the small networks
        self.all = sorted({*self.learn, *self.dates})

    def tape(self, day):
        """(times in seconds, sides, targets) of one day. About 5 MB per day stay in memory."""
        if day not in self.tapes:
            t, side = to_arrays(load_day(self.symbol, day, self.unlock), day); y = ev.imbalance(*ev.step_counts(t, side, 5.0)[:, 1:])
            if self.merge: t, side = self.merge(t, side)
            self.tapes[day] = t, side.astype(np.int8), y.astype(np.float32)
        return self.tapes[day]

    def targets(self):
        return np.concatenate([self.tape(d)[2] for d in self.learn])

    def memories(self, dates, powers=LADDER[7]):
        """{date: (2, steps, K)}: the fading counts of Part 1."""
        return {d.date: d.memory(powers) for d in ev.walk(self.symbol, dates, 5.0, powers, self.unlock, change=self.merge)}

    def score(self, models, powers=(22,), each=None):
        """Losses and hits per day for every model, from the first day of the month on. `each` fits the classic Hawkes models."""
        return ev.rolling(ev.walk(self.symbol, self.dates, 5.0, powers, self.unlock, each, self.merge), models, PAST, PAST)

def workers():
    """How many training runs go side by side: one per core, four at most, and 3 GB of memory for each. They need up to 1.5 GB."""
    return max(1, min(4, os.cpu_count(), int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 3e9)))

def fetch(job):
    """Downloads and cleans all days of a few months, one after the other. Do this once per coin before several workers start, or two of them
    could write the same file at the same moment."""
    symbol, names, unlock = job
    for day in sorted({d for name in names for d in Month(symbol, name).all}): load_day(symbol, day, unlock)

def known(signals):
    """Turns finished signals, {date: one number or one row of numbers per step}, into a model for the scoring."""
    return lambda past, today: [(ALL, lambda d: signals[d.date], None)]
