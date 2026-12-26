"""Python's side of engine/neural.cpp. The network is trained in Python and always run in C++, so the code that is scored is the code that is timed."""
import copy, ctypes, platform, subprocess
from functools import lru_cache
import numpy as np
from hawkesflow.data import ROOT

BUILD = ROOT / "engine/build"

@lru_cache
def flags():
    """-O3, the vector instructions of this machine if the compiler knows how to ask for them, and no care for floating-point alarms
    that nobody listens to. Without the last one GCC refuses to do several exp() at once."""
    for native in (["-march=native"], ["-mcpu=native"], []):
        if not native or subprocess.run(["c++", *native, "-x", "c++", "-fsyntax-only", "-"], input="int main(){}", text=True, capture_output=True).returncode == 0:
            return ["-O3", "-std=c++17", "-fno-math-errno", "-fno-trapping-math", *native]

def build(source, name, *extra):
    BUILD.mkdir(exist_ok=True); out = BUILD / name
    if not out.exists() or out.stat().st_mtime < max(f.stat().st_mtime for f in (ROOT / "engine").glob("*.?pp")):
        subprocess.run(["c++", *flags(), *extra, str(ROOT / "engine" / source), "-o", str(out)], check=True)
    return out

def flat(p):
    """The weights in the order of NeuralHawkes::load()."""
    return np.concatenate([np.asarray(x, float).ravel() for x in (p["W"], p["U"], p["d"], np.asarray(p["rates"]).T, p["base"], p["read"], p["read0"], p["scale"])])

class Runner:
    """Runs one trained network over consecutive days. The memory is carried over midnight."""
    def __init__(self, p):
        self.D = p["U"].shape[0]; suffix = "dylib" if platform.system() == "Darwin" else "so"
        self.lib = ctypes.CDLL(str(build("neural.cpp", f"neural{self.D}.{suffix}", f"-DCELLS={self.D}", "-shared", "-fPIC")))
        self.lib.state_size.restype = self.lib.weight_count.restype = ctypes.c_long; self.lib.loglik.restype = ctypes.c_double; w = flat(p); assert len(w) == self.lib.weight_count()
        self.state = np.zeros(self.lib.state_size(), np.float32); self.last = np.zeros(1); self.lib.fresh(_(self.state), _(w))

    def feed(self, t, side, grid, paths=0, seed=0, h=5.0):
        """More trades. Returns the hidden state at the times `grid`. With `paths`, also what the network itself expects of the next h seconds, from that
        many possible futures: buys and sells in the even ones, buys and sells in the odd ones."""
        t, side, grid = np.ascontiguousarray(t, float), np.asarray(side, np.int8), np.ascontiguousarray(grid, float); out = np.empty((len(grid), 4 + self.D), np.float32)
        self.lib.run(_(self.state), _(self.last), ctypes.c_long(len(t)), _(t), _(side), ctypes.c_long(len(grid)), _(grid), ctypes.c_double(h), paths, ctypes.c_uint64(seed), _(out))
        return (out[:, 4:], out[:, :4]) if paths else out[:, 4:]

    def day(self, t, side, paths=0, seed=0, h=5.0):
        """One day of trades, t in seconds since midnight. The same answers, at the end of every step of h seconds."""
        out = self.feed(t, side, h * np.arange(1, round(86_400 / h)), paths, seed, h); self.last -= 86_400.0; return out

    def copy(self):
        """A twin in the same state, to try something out."""
        twin = copy.copy(self); twin.state, twin.last = self.state.copy(), self.last.copy(); return twin

    def loglik(self, t, side, points=16):
        """The log-likelihood of one day of trades, with a finer integral than the one used in training."""
        x, w = np.polynomial.legendre.leggauss(points); x, w = (x + 1) / 2, w / 2; t, side = np.ascontiguousarray(t, float), np.asarray(side, np.int8)
        ll = self.lib.loglik(_(self.state), _(self.last), ctypes.c_long(len(t)), _(t), _(side), points, _(x), _(w)); self.last -= 86_400.0; return ll

def _(a): return a.ctypes.data_as(ctypes.c_void_p)
