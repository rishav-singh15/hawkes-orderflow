"""The neural Hawkes process of Mei and Eisner (2017), with either of two goals: the likelihood of the trades, or the forecast of the
next five seconds. The network is a continuous-time LSTM. It has D cells, and between trades each cell fades towards a target of its own.

Three things differ from the paper, all about time scales. Trades here are microseconds to minutes apart, and with the usual start the
network never finds both ends:
- the cells start with half-lives spread evenly (in powers) from 1 ms to 67 s, the range of the ladder in Part 1;
- a slow cell sees many more trades before it fades, so each trade moves it less at the start;
- the decay rate is an exponential of its inputs and not a softplus, so that one step of learning means the same at 1 ms and at 67 s."""
from functools import partial
from .learn import jax, jnp, learn
import numpy as np

EPS = 1e-3                                                           # seconds. Below this, time is linear for the integral, above it logarithmic
NODES, WEIGHTS = np.polynomial.legendre.leggauss(4); NODES, WEIGHTS = (NODES + 1) / 2, WEIGHTS / 2

def init(seed, D, rate):
    """rate: trades per second and side. All weights are float32, in one dict."""
    k = jax.random.split(jax.random.PRNGKey(seed), 5); r = 1 / np.sqrt(D)
    decay = np.log(2) / np.geomspace(1e-3, 67.0, D); seen = 1 + 2 * rate / decay      # trades that a cell sees before it fades
    logit = lambda p: np.log(p / (1 - p)); one = np.ones(D)
    bias = np.r_[logit(0.7 / seen), 3 * one, logit(0.1 / seen), 3 * one, one, 0 * one, np.log(decay)]   # input, forget, the same for the target, output, value, decay
    W = jax.random.normal(k[0], (2, 7, D)) * jnp.array([.1, .1, .1, .1, .1, 1., .1])[None, :, None]
    p = dict(W=W.reshape(2, 7 * D), U=jax.random.normal(k[1], (D, 7 * D)) * 0.1 * r, d=jnp.array(bias),
             rates=jax.random.normal(k[2], (D, 2)) * 0.1, base=jnp.full(2, 0.5), read=jnp.zeros(D), read0=jnp.zeros(()), scale=jnp.array([rate]))
    return jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), p)

def empty(B, D):
    z = jnp.zeros((B, D)); return z, z, z + 1, z                      # cells, their targets, decay rates, output gates

def fade(state, dt):
    """The hidden state dt seconds after the last trade. dt has the shape of the cells without the last axis."""
    c, target, decay, gate = state; return gate * jnp.tanh(target + (c - target) * jnp.exp(-decay * dt[..., None]))

def intensity(p, h):
    return p["scale"] * jax.nn.softplus(h @ p["rates"] + p["base"])

def trade(p, state, x):
    """One trade: let the cells fade, then update them."""
    side, dt = x; c, target, decay, gate = state
    now = target + (c - target) * jnp.exp(-decay * dt[:, None]); g = p["W"][side] + (gate * jnp.tanh(now)) @ p["U"] + p["d"]
    i, f, ti, tf, out, z, k = jnp.split(g, 7, axis=1); s = jax.nn.sigmoid; z = jnp.tanh(z)
    return s(f) * now + s(i) * z, s(tf) * target + s(ti) * z, jnp.exp(jnp.minimum(k, 9.0)), s(out)

def loglik_step(p, state, x):
    """The trade's share of the log-likelihood: log rate at the trade, minus the integral of the rates since the last one."""
    side, dt = x; grow = jnp.log1p(dt / EPS)[:, None]; at = EPS * jnp.expm1(grow * NODES)                       # nodes, dense near the last trade
    each = [s[:, None, :] for s in state]; rates = intensity(p, fade(each, at)).sum(-1)
    integral = (rates * (at + EPS) * grow * WEIGHTS).sum(1)
    here = jnp.take_along_axis(intensity(p, fade(state, dt)), side[:, None], 1)[:, 0]
    return trade(p, state, x), jnp.log(here + 1e-9) - integral

def forecast(p, h):
    return h @ p["read"] + p["read0"]

def loss_likelihood(p, state, chunk):
    state, ll = jax.lax.scan(partial(loglik_step, p), state, (chunk["side"], chunk["dt"])); return -ll.mean(), state

def loss_forecast(p, state, chunk):
    def step(s, x): s = trade(p, s, x); return s, s
    state, every = jax.lax.scan(step, state, (chunk["side"], chunk["dt"]))
    row, col = chunk["row"], chunk["col"]; error = forecast(p, fade([s[row, col] for s in every], chunk["wait"])) - chunk["y"]
    return (chunk["use"] * error ** 2).sum() / chunk["use"].sum(), state

LOSS = dict(likelihood=loss_likelihood, forecast=loss_forecast)

def chunks(days, B, T):
    """Lay the days end to end, cut them into B streams and those into pieces of T trades. Every piece knows which forecasts fall into it.

    days: list of (t, side, y), with t in seconds since midnight and y the targets at 5 s, 10 s, ... The memory runs on over midnight."""
    H = 5.0; t = np.concatenate([d[0] + i * 86_400.0 for i, d in enumerate(days)]); side = np.concatenate([d[1] for d in days]).astype(np.int32)
    grid = np.concatenate([i * 86_400.0 + H * np.arange(1, len(d[2]) + 1) for i, d in enumerate(days)]); y = np.concatenate([d[2] for d in days])
    dt = np.diff(t, prepend=t[0]).astype(np.float32); n = len(t) // (B * T); last = np.searchsorted(t, grid, "right") - 1
    keep = (last >= 0) & (last < n * B * T); last, grid, y = last[keep], grid[keep], y[keep]
    length = n * T; col = last // length; piece, row = np.divmod(last % length, T)
    order = np.argsort(piece, kind="stable"); size = np.bincount(piece, minlength=n); most = size.max(); place = np.arange(len(piece)) - np.repeat(np.r_[0, np.cumsum(size)[:-1]], size)
    pad = lambda x, kind: (z := np.zeros((n, most), kind), z.__setitem__((piece[order], place), x[order]))[0]
    cut = lambda x: x[:n * B * T].reshape(B, n, T).transpose(1, 2, 0)
    return dict(side=cut(side), dt=cut(dt), row=pad(row, np.int32), col=pad(col, np.int32), wait=pad((grid - t[last]).astype(np.float32), np.float32),
                y=pad(y.astype(np.float32), np.float32), use=pad(np.ones(len(y), np.float32), np.float32))

def train(days, goal, D=16, passes=3, lr=0.01, B=64, T=128, seed=0, say=None):
    """Learn from the given days. In every pass, half of the streams have buys and sells swapped: the market has no favourite side,
    and this doubles what there is to learn from."""
    data = chunks(days, B, T); rng = np.random.default_rng(seed); swap = [rng.permutation(B) < B // 2 for _ in range(passes)]
    def piece(k, i):
        c = {a: x[i] for a, x in data.items()}
        return c | dict(side=c["side"] ^ swap[k][None, :], y=np.where(swap[k][c["col"]], -c["y"], c["y"]))
    rate = sum(len(d[0]) for d in days) / (86_400.0 * len(days)) / 2
    return learn(LOSS[goal], init(seed, D, rate), passes, len(data["side"]), lr, piece, empty(B, D), say)
