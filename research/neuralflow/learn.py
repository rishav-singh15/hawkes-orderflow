"""How every network here learns: Adam, written out, with the average of the last weights as the answer."""
import os
from functools import partial
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")     # the experiments run one process per core
import jax, jax.numpy as jnp
import numpy as np

FIXED = ("scale", "mean", "unit")                                    # units of measurement, not learned
each = jax.tree_util.tree_map

@partial(jax.jit, static_argnames="loss")
def step(loss, p, m, v, n, state, piece, lr):
    """One step of Adam. A gradient longer than 1 is cut to length 1."""
    (value, state), g = jax.value_and_grad(loss, has_aux=True)(p, state, piece)
    size = jnp.sqrt(sum((x ** 2).sum() for x in jax.tree_util.tree_leaves(g))); g = each(lambda x: x / jnp.maximum(size, 1.0), g)
    m = each(lambda a, b: 0.9 * a + 0.1 * b, m, g); v = each(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
    p = {k: x if k in FIXED else x - lr * (m[k] / (1 - 0.9 ** n)) / (jnp.sqrt(v[k] / (1 - 0.999 ** n)) + 1e-8) for k, x in p.items()}
    return p, m, v, jax.lax.stop_gradient(state), value

def learn(loss, p, passes, n, lr, piece, state=None, say=None):
    """loss(p, state, piece) -> (value, state).   piece(k, i): what step i of pass k learns from, out of n.   state: at the start of each pass.

    The learning rate falls to zero along half a cosine. The targets are mostly noise, so single weights jump about.
    What comes back is their average over the last third of all steps, which is calmer and scored better on August."""
    p = each(lambda x: jnp.asarray(x, jnp.float32), p); m = v = each(jnp.zeros_like, p); total, done, mean, count = passes * n, 0, None, 0
    for k in range(passes):
        s, losses = state, []
        for i in range(n):
            done += 1; p, m, v, s, value = step(loss, p, m, v, done, s, each(jnp.asarray, piece(k, i)), lr * 0.5 * (1 + np.cos(np.pi * done / total)))
            losses.append(value)
            if done > total * 2 // 3: count += 1; mean = p if mean is None else each(lambda a, b: a + (b - a) / count, mean, p)
        if say: say(f"pass {k + 1}: loss {float(np.mean(jax.device_get(losses))):.5f}")
    return {k: np.asarray(x) for k, x in mean.items()}
