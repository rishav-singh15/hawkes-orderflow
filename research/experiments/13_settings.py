"""September chooses the settings of Part 2, by the rule of Part 1: take the best average R2 of the two coins, then the cheapest setting within
1% of it. Every family has six settings to choose from (neuralflow/contenders.py). Networks learn from July and August.

python research/experiments/13_settings.py          about an hour on two cores. Writes research/neuralflow/settings.yaml"""
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import yaml
from hawkesflow import evaluate as ev, runlog
from hawkesflow.data import ROOT
from neuralflow.arena import LEARN, PAST, Month, fetch, known, workers
from neuralflow.contenders import SETTINGS, signals

COINS, MONTH = ("BTCUSDT", "ETHUSDT"), "2026-09"

def run(job):
    """One family on one coin: the R2 of its six settings."""
    symbol, family = job; m, out = Month(symbol, MONTH), []
    for s in SETTINGS[family]:
        start = time.time(); r = m.score({family: known(signals(family, m, **s))})[family]; out.append(ev.r2(r["loss"], r["loss0"]))
        print(f"{symbol} {family} {s} {out[-1]:.4f}   {time.time() - start:.0f} s", flush=True)
    return out

if __name__ == "__main__":
    jobs = [(s, f) for f in ("neural", "trees", "gru", "net", "damped") for s in COINS]
    with ProcessPoolExecutor(workers()) as pool: list(pool.map(fetch, [(s, (MONTH,), False) for s in COINS])); r2 = dict(zip(jobs, pool.map(run, jobs)))
    chosen, mean = {}, {f: np.mean([r2[s, f] for s in COINS], axis=0) for f in SETTINGS}
    for f, r in mean.items():
        chosen[f] = SETTINGS[f][int(np.argmax(r >= 0.99 * r.max()))]                      # argmax finds the first True: the cheapest
        print(f"{f:8s}" + "".join(f"{x:8.4f}" for x in r) + f"   -> {chosen[f]}")
    runlog.save("13_settings", dict(month=MONTH, learn_days=LEARN, days_for_the_line=PAST, settings=SETTINGS), average_r2=mean,
                r2_by_coin={s: {f: r2[s, f] for f in SETTINGS} for s in COINS}, chosen=chosen)
    plain = {f: {k: list(v) if isinstance(v, tuple) else v for k, v in s.items()} for f, s in chosen.items()}
    (ROOT / "research/neuralflow/settings.yaml").write_text("# Chosen on September 2026 by research/experiments/13_settings.py. Fixed by the git tag prereg-v2.\n" + yaml.safe_dump(plain, sort_keys=False))
