"""Every run leaves one small JSON file in results/: what was run, on which commit, and the numbers.

The files hold per-day losses and totals only, never prices, trades or signals: Binance's terms do not
allow passing the data on."""
import json, subprocess
from datetime import datetime, timezone
import numpy as np
from .data import ROOT

def commit():
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    try:
        return git("rev-parse", "--short", "HEAD") + ("+edits" if git("status", "--porcelain", "research", "engine", "hls", "config") else "")
    except OSError:
        return "no git"

def save(name, config, **numbers):
    path = ROOT / "results" / f"{name}.json"; path.parent.mkdir(exist_ok=True)
    head = dict(run=name, commit=commit(), when=datetime.now(timezone.utc).isoformat(timespec="seconds"), config=config)
    line = lambda k, v: f' "{k}": {json.dumps(v, default=lambda x: np.asarray(x).tolist())}'
    path.write_text("{\n" + ",\n".join(line(k, v) for k, v in {**head, **numbers}.items()) + "\n}\n")
    print("saved", path.relative_to(ROOT))

def load(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())
