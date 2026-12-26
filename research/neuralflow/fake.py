"""Fake markets, where the truth is known: decisions come from a Hawkes process, and each one reaches the market in one or more pieces."""
import numpy as np
from hawkesflow.model import betas_for, simulate

# The true process. The numbers are the rounded medians of 152 real Bitcoin days after merging bursts, made equal for buys and sells.
POWERS = (22, 26)                                                    # half-lives of 4.2 s and 67 s
MU = np.array([0.11, 0.11])                                          # decisions per second that nobody set off
A = np.array([[0.75, 0.08, 0.04, 0.06], [0.04, 0.06, 0.75, 0.08]])   # rows: buys, sells. Columns: after a buy (4 s, 67 s), after a sell

def cut(t, side, split, sizes, gap_ms, rng):
    """Each decision is split up with probability `split`, into as many pieces as a real burst has. Nobody who sees only the
    trades is told which trades belong together.   sizes[k]: how many real bursts had k pieces, from k = 2 on."""
    chance = np.array(sizes, float); chance[:2] = 0
    pieces = np.where(rng.random(len(t)) < split, rng.choice(len(chance), len(t), p=chance / chance.sum()), 1)
    first = np.repeat(np.arange(len(t)), pieces); start = np.r_[0, np.cumsum(pieces)[:-1]]
    wait = rng.exponential(gap_ms * 1e-3, len(first)); wait[start] = 0.0
    late = np.cumsum(wait); late -= late[start][first]
    when = t[first] + late; order = np.argsort(when, kind="stable")
    return when[order], side[first][order]

def market(split, sizes, seed, days=2, gap_ms=1.0, warm=1800.0):
    """`days` days of trades: a list of (decision times, sides, trade times, sides). Half an hour before them is thrown away."""
    T = 86_400.0; rng = np.random.default_rng(seed)
    t, side = simulate(MU, A, betas_for(POWERS), warm + days * T, seed, np.zeros((2, 2)))
    tape = cut(t, side, split, sizes, gap_ms, rng)
    def day(t, side, d):
        k = (t > warm + d * T) & (t <= warm + (d + 1) * T); return t[k] - warm - d * T, side[k]
    return [(*day(t, side, d), *day(*tape, d)) for d in range(days)]

def gain_of_a_fast_memory(share, rate, gap_ms=1.0):
    """What the log-likelihood gains per trade when one memory explains the pieces and nothing else (nats, report/why.md).

    A piece comes about `gap_ms` after the trade before it. The model gives it the rate share / gap in place of rate / 2.
    All other trades pay for that with a base rate that is lower by the factor (1 - share)."""
    q = np.asarray(share, float); fast = np.log(np.maximum(2 * q / (rate * gap_ms * 1e-3), 1e-300)) - 1
    return np.maximum(q * fast + (1 - q) * np.log1p(-q), 0.0)
