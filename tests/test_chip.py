"""The damped regression in whole numbers, and the two circuits. Made-up trades only."""
import os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import pytest
from hawkesflow import evaluate as ev
from hawkesflow.data import ROOT
pytest.importorskip("jax"); pytest.importorskip("sklearn")
from neuralflow import damped, export, fake

PATH = f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"; YOSYS = shutil.which("yosys", path=PATH) or shutil.which("yowasp-yosys", path=PATH)
PICK = dict(damped=dict(powers=(22, 26), fast=19, ratios=False), net=dict(inputs="plain", H=8), trees=dict(inputs="plain"), gru=dict(D=8), neural=dict(D=8))      # only the first one is used

def test_the_bits_of_the_chip_are_enough(tmp_path):
    """The whole-number engine that the circuit copies, next to the same formula in Python with all its digits. Half a percent of the forecast's
    variance is allowed to get lost, which is about what September allows (results/16_fixed_point.json)."""
    _, _, t, side = fake.market(0.15, [0, 0, 60, 20, 10, 5, 2, 1, 1, 1], seed=5, days=1)[0]; t = np.round(t * 1e6) / 1e6; y = ev.imbalance(*ev.step_counts(t, side, 5.0)[:, 1:])
    Z, _, _ = damped.states(t, side.astype(np.int64), 5.0 * np.arange(1, 17_280), damped.betas_for((22, 26)), damped.betas_for((19,))[0], np.zeros((2, 2)), np.zeros(2))
    x = Z[:, 0] - Z[:, 1]; w = ev.calibrate(x, y); want = ev.apply(w, x)
    got = export.replay(export.program(PICK, tmp_path, "-DBITS=WHOLE(9,10,7,4,6,3,8)"), {"differences": np.r_[0.0, w]}, t, side, tmp_path)["Z9W10D7T4R6M3Q8"]
    assert np.mean((got - want) ** 2) < 0.005 * want.var()

@pytest.mark.skipif(not YOSYS, reason='pip install -e ".[chip]"')
@pytest.mark.parametrize("top, cycles", [("damped", 7), ("regression", 12)])
def test_the_circuit_says_what_the_engine_says(top, cycles):
    said = subprocess.run(["bash", str(ROOT / "chip/check.sh"), top, "20000"], env=os.environ | dict(PATH=PATH, PYTHON=sys.executable), capture_output=True, text=True)
    assert said.stdout.strip() == f"20000 trades, 0 outputs differ from the reference, {cycles} clock cycles each", said.stdout + said.stderr
