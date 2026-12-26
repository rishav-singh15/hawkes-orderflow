"""The locked test of Part 2, on days that did not exist when the plan was written. Everything it does is fixed in report/PREREGISTRATION_2.md.

python research/experiments/18_february.py rehearsal          on October 2026, as often as you like. Quick once 14_all_models.py has trained the networks
python research/experiments/18_february.py                    February 2027, once, from 1 March on. Needs the tag prereg-v2
python research/experiments/18_february.py --again            repeats it later, for checking, into a separate file

It trains three networks per coin on December and January, so it takes an hour or two. The January test of Part 1 has to be done first
(07_final_test.py fresh), because the networks look at January's trades."""
import subprocess, sys
from datetime import date
from pathlib import Path
import numpy as np
from hawkesflow import runlog
from hawkesflow.data import ROOT, read_raw
from neuralflow.arena import PAST, Month
sys.path.insert(0, str(Path(__file__).parent)); part2 = __import__("14_all_models")

REHEARSAL, AGAIN = "rehearsal" in sys.argv, "--again" in sys.argv; MONTH = "2026-10" if REHEARSAL else "2027-02"
QUESTIONS = [("damped instead of the regression of Part 1", (0, "damped"), (3, "regression")), ("neural instead of damped", (0, "neural"), (0, "damped")),
             ("neural: forecast instead of likelihood", (0, "neural, forecast"), (0, "neural, likelihood, endless futures"))]
FROZEN = ["config", "engine", "research/hawkesflow", "research/neuralflow", "research/experiments/14_all_models.py", "research/experiments/18_february.py", "report/PREREGISTRATION_2.md"]

def missing(symbol):
    """The days on which more than 1% of the trade IDs are missing. The plan leaves them out, whatever their score."""
    out, last = [], None
    for d in Month(symbol, MONTH).dates[PAST - 1:]:
        ids = read_raw(symbol, d, REHEARSAL).agg_id.to_numpy(); start = ids.min() if last is None else last + 1
        if last is not None and 1 - len(ids) / (ids.max() - start + 1) > 0.01: out.append(d)
        last = ids.max()
    return out

if __name__ == "__main__":
    name = "18_rehearsal" if REHEARSAL else "18_february" + ("_again" if AGAIN else "")
    if not REHEARSAL and not AGAIN:
        git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)
        if date.today() < date(2027, 3, 1): sys.exit("February 2027 is not over yet. Try: python research/experiments/18_february.py rehearsal")
        if (ROOT / f"results/{name}.json").exists(): sys.exit("These days have been opened already. Add --again to check the numbers.")
        if git("rev-parse", "prereg-v2").returncode: sys.exit("The tag prereg-v2 is missing. It has to be older than the first day of February.")
        if git("diff", "--quiet", "prereg-v2", "--", *FROZEN).returncode: sys.exit("The code or the plan has changed since the tag prereg-v2. Undo it, or explain it.")
        if not (ROOT / "results/07_fresh_test.json").exists(): sys.exit("First the January test of Part 1: python research/experiments/07_final_test.py fresh")
    loss, constant, like = part2.everything((MONTH,), REHEARSAL); left_out = {}
    for s in part2.COINS:
        left_out[s] = missing(s); keep = np.array([d not in left_out[s] for d in Month(s, MONTH).dates[PAST:]])
        loss[s] = {k: x[keep] for k, x in loss[s].items()}; constant[s] = constant[s][keep]
    part2.QUESTIONS = QUESTIONS; part2.report(name, loss, constant, like, months=(MONTH,), days_left_out=left_out)
