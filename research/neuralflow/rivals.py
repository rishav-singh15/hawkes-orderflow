"""Three machine learning rivals of the 30 ns regression: a small network and boosted trees on the same fading memories, and a GRU that
reads the buys and sells of every second. They see what the other models see, when each trade happened and who started it, and nothing else."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from hawkesflow.evaluate import apply, calibrate, imbalance
from .learn import jax, jnp, learn

def features(memory):
    """For every half-life the imbalance and the logarithm of how much was going on.   memory: (2, steps, K) fading counts."""
    return np.hstack([imbalance(*memory), np.log1p(memory.sum(0))]).astype(np.float32)

def swap(x):
    """What the features would be if every buy had been a sell."""
    K = x.shape[1] // 2; return np.hstack([-x[:, :K], x[:, K:]])

# --- a small network: two hidden layers, plus a straight line past them. With the hidden layers at zero it is the regression.

def net(p, x):
    x = (x - p["mean"]) * p["unit"]; h = jax.nn.relu(jax.nn.relu(x @ p["A"] + p["a"]) @ p["B"] + p["b"]); return x @ p["line"] + p["line0"] + h @ p["out"]

def net_loss(p, state, piece):
    x, y, decay = piece; return ((net(p, x) - y) ** 2).mean() + decay * sum((p[k] ** 2).sum() for k in ("A", "B", "out")), state

def train_net(x, y, H=16, passes=4, lr=0.003, decay=1e-5, batch=1024, seed=0, say=None):
    rng = np.random.default_rng(seed); N = x.shape[1]; K = N // 2; keys = jax.random.split(jax.random.PRNGKey(seed), 2)
    p = dict(mean=np.r_[np.zeros(K), x[:, K:].mean(0)], unit=np.r_[1 / x[:, :K].std(0), 1 / x[:, K:].std(0)], line=np.zeros(N), line0=0.0,
             A=jax.random.normal(keys[0], (N, H)) / np.sqrt(N), a=np.zeros(H), B=jax.random.normal(keys[1], (H, H)) / np.sqrt(H), b=np.zeros(H), out=np.zeros(H))
    n = len(y) // batch; order = [rng.permutation(len(y)) for _ in range(passes)]
    def piece(k, i):
        rows = order[k][i * batch:(i + 1) * batch]; half = batch // 2
        return np.vstack([x[rows[:half]], swap(x[rows[half:]])]), np.r_[y[rows[:half]], -y[rows[half:]]].astype(np.float32), np.float32(decay)
    p = learn(net_loss, p, passes, n, lr, piece, say=say); go = jax.jit(net); return p, lambda x: np.asarray(go(p, x), float)

# --- boosted trees

def train_trees(x, y, leaves=16, trees=200, lr=0.05, smallest=500, line=True, seed=0):
    """With `line`, the trees only have to learn what the regression leaves over. Trees need many cuts to draw a straight line."""
    K = x.shape[1] // 2; two = np.vstack([x, swap(x)]); target = np.r_[y, -y]
    w = calibrate(x[:, :K], y) if line else np.zeros(K + 1); base = lambda x: apply(w, x[:, :K])
    model = HistGradientBoostingRegressor(max_leaf_nodes=leaves, max_iter=trees, learning_rate=lr, min_samples_leaf=smallest, early_stopping=False, random_state=seed)
    model.fit(two, target - base(two)); return (w, model), lambda x: base(x) + model.predict(x)

# --- a GRU over seconds

WARM = 600

def cell(p, h, x):
    s = jax.nn.sigmoid; part = lambda k, h: x @ p[f"W{k}"] + h @ p[f"U{k}"] + p[f"b{k}"]
    z = s(part(0, h)); return h + z * (jnp.tanh(part(2, h * s(part(1, h)))) - h)

def run(p, h, x):
    def one(h, x): h = cell(p, h, x); return h, h
    return jax.lax.scan(one, h, x)

def gru_loss(p, h, piece):
    x, y = piece; h, H = run(p, h, x); return ((H[4::5] @ p["read"] + p["read0"] - y) ** 2).mean(), h    # a forecast every 5 seconds

def train_gru(x, y, D=16, passes=5, lr=0.005, B=64, T=300, seed=0, say=None):
    """x: seconds x 2, the logarithm of 1 + buys and 1 + sells.   y: the target after every fifth second."""
    rng = np.random.default_rng(seed); k = jax.random.split(jax.random.PRNGKey(seed), 6); r = 0.3 / np.sqrt(D); speed = 1 / np.geomspace(1, 100, D)
    p = {f"W{i}": jax.random.normal(k[i], (2, D)) * (1.0 if i == 2 else 0.1) for i in range(3)} | {f"U{i}": jax.random.normal(k[3 + i], (D, D)) * r for i in range(3)}
    p |= dict(b0=np.log(speed / (1.001 - speed)), b1=np.ones(D), b2=np.zeros(D), read=np.zeros(D), read0=0.0)      # units remember from 1 to 100 seconds
    n = len(x) // (B * T); x = x[:n * B * T].reshape(B, n, T, 2).astype(np.float32); y = y[:n * B * T // 5].reshape(B, n, T // 5).astype(np.float32)
    flip = [rng.permutation(B) < B // 2 for _ in range(passes)]
    def piece(k, i):
        f = flip[k]; a = x[:, i]; return np.where(f[:, None, None], a[:, :, ::-1], a).transpose(1, 0, 2), np.where(f[:, None], -y[:, i], y[:, i]).T
    p = learn(gru_loss, p, passes, n, lr, piece, np.zeros((B, D), np.float32), say); go = jax.jit(run)
    def forecast(x):
        """x: days x seconds x 2, all days at once. The first WARM seconds of each belong to the day before and only fill the memory."""
        _, H = go(p, np.zeros((len(x), D), np.float32), x.transpose(1, 0, 2).astype(np.float32)); return np.asarray(H[WARM + 4::5] @ p["read"] + p["read0"], float).T
    return p, forecast
