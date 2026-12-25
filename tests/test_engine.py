"""The C++ engines against Python: every model, every step of a simulated day, on trades that contain bursts."""
import numpy as np
import pytest
from hawkesflow import data, evaluate as ev, export, forecasters as fc, model as m
from test_forecasts import A, MU, make_days

NAMES = ["B1", "B2:22", "B3:32", *(f"B4:{k}" for k in (2, 3, 4, 5, 7)), "H1:1", *(f"H2:{k}" for k in (2, 3, 4, 5, 7))]
GAP = {n: 0 if n in ("B1", "H1:1") else 10 for n in NAMES}         # two of them count every trade, so both rules are tested
KEY = lambda n: n if n[:2] in ("B4", "H1", "H2") else n[:2]
SETTLED = 400                                       # steps to skip: Python starts a new burst at midnight, the engine does not

@pytest.fixture(scope="module")
def replayed(tmp_path_factory):
    """Python's forecasts for the third day, and what the compiled engines say about the same raw trades."""
    tmp = tmp_path_factory.mktemp("engine")
    raw = [m.simulate(MU, A, m.BETAS, ev.DAY, seed, np.zeros((2, 5))) for seed in (1, 2, 3)]
    raw = [(np.round(t * 1e6) / 1e6, s) for t, s in raw]                        # whole microseconds, like the exchange
    want, weights = {}, {}
    for gap in (0, 10):
        change = data.merge_bursts(gap) or (lambda t, s: (t, s))
        days = make_days([change(*e) for e in raw], hawkes={n: fc.LADDER[int(n[3:])] for n in NAMES if n[0] == "H"})
        past, today = days[:2], days[2]
        models = {n: fc.build(n) for n in NAMES if GAP[n] == gap}
        weights |= export.engine_weights(models, GAP, past, today)
        for name, model in models.items():
            (_, signal, _), = model(past, today)
            line = ev.calibrate(np.concatenate([signal(d) for d in past]), np.concatenate([d.y for d in past]))
            want[name] = ev.apply(line, signal(today))
    (t0, s0), (t1, s1) = raw[1:]; warm = t0 > ev.DAY - 3600
    exe = export.compile_engine("replay.cpp", tmp / "replay")
    return want, export.replay(exe, weights, np.r_[t0[warm] - ev.DAY, t1], np.r_[s0[warm], s1], tmp, warm=3600.0)

@pytest.mark.parametrize("name", NAMES)
def test_engine_matches_python(name, replayed):
    want, got = replayed[0][name], replayed[1][KEY(name)]
    assert len(want) == len(got) == 17_279
    # Python keeps time in seconds, good to about 1e-11 s late in the day. For a 0.26 ms memory that shows as 1e-9 here.
    assert np.abs(want - got)[SETTLED:].max() < 1e-8

@pytest.mark.parametrize("name, doubles", [("b4", "B4:3"), ("hawkes", "H2:4")])
def test_whole_number_engine_is_close_and_gets_closer_with_more_bits(name, doubles, replayed):
    got = replayed[1]
    error = [np.abs(got[doubles] - got[f"{name}/Z{z}W16D18T10Q16"])[SETTLED:].max() for z in (4, 8, 16)]
    assert error[2] < 2e-3 and error[2] < error[1] < error[0]
