"""How fast and how big are the two models as circuits? Synthesis, placement and routing with open tools, for a Lattice ECP5 (LFE5U-45F).

pip install -e ".[chip]"
python research/experiments/17_chip.py          about half an hour, most of it for the simulation after synthesis

Three things are checked first, each against the whole-number engine in C++, bit for bit: the Verilog on made-up trades, the Verilog on the busiest
September day of each coin, and the net of lookup tables and multipliers that comes out of synthesis. Nothing here ran on a board."""
import json, os, re, statistics, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from hawkesflow import evaluate as ev, export as part1, final, runlog
from hawkesflow.data import ROOT, days
from neuralflow import contenders
from neuralflow.arena import PAST, Month

BUSIEST = {"BTCUSDT": "2026-09-08", "ETHUSDT": "2026-09-11"}; CHIP, BUILD, SEEDS = ROOT / "chip", ROOT / "chip/build", (1, 2, 3, 4, 5)
CIRCUITS = {"regression, 1 bit per cycle": ("regression", 1), "regression, 2 bits per cycle": ("regression", 2), "regression, 3 bits per cycle": ("regression", 3), "damped": ("damped", None)}
ENV = os.environ | dict(PATH=f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}", PYTHON=sys.executable)

def tool(name, *args):
    r = subprocess.run([f"yowasp-{name}", *map(str, args)], cwd=BUILD, env=ENV, capture_output=True, text=True, check=True); return r.stdout + r.stderr

def check(top, bits, *trades, after=False):
    """(trades, outputs that differ, clock cycles per trade)"""
    env = ENV | (dict(BITS=str(bits)) if bits else {}) | (dict(AFTER="1") if after else {})
    said = subprocess.run(["bash", str(CHIP / "check.sh"), top, *map(str, trades)], env=env, capture_output=True, text=True).stdout.splitlines()[-1]; print(f"  {said}", flush=True)
    return dict(zip(("trades", "outputs_that_differ", "cycles"), map(int, re.findall(r"\d+", said))))

def real_trades(symbol, day, tmp):
    """The weights that both models would have used on that day, and its trades."""
    n = final.settings()["days_of_history"]; (_, w, _), = final.weights_by_day(symbol, days("2026-08-01", day)[-n - 1:], n)
    m = Month(symbol, "2026-09"); X = contenders.damped_line(m, 0, **contenders.SETTINGS["damped"][0]); i = m.dates.index(day); past = m.dates[i - PAST:i]
    line = ev.calibrate(np.vstack([X[d] for d in past]), np.concatenate([m.tape(d)[2] for d in past]).astype(float))
    part1.write_weights({"regression": w["B4:3"], "differences": np.r_[0.0, line]}, tmp / f"{symbol}.txt"); part1.write_events(*m.tape(day)[:2], tmp / f"{symbol}.bin")

def build(top, bits):
    """Synthesis once, then placement and routing with five random starts for the fastest and the most common speed grade."""
    name = f"{top}{bits or ''}"; width = dict(regression="-D WEIGHTS=40 -D OUT=14 -D BURST", damped="-D WEIGHTS=48 -D OUT=16")[top]
    tool("yosys", "-q", "-p", f"read_verilog -sv ../{top}.v; {f'chparam -set BITS {bits} {top};' if bits else ''} read_verilog -sv -D TOP={top} {width} ../pins.v; synth_ecp5 -top pins -json {name}.json"); mhz = {}
    for grade in (8, 6):
        for seed in SEEDS:
            tool("nextpnr-ecp5", "--45k", "--package", "CABGA554", "--speed", grade, "--json", f"{name}.json", "--lpf-allow-unconstrained", "--freq", 250, "--timing-allow-fail", "--seed", seed, "--report", f"{name}.report", "-q")
            r = json.loads((BUILD / f"{name}.report").read_text()); mhz.setdefault(grade, []).append(round(next(iter(r["fmax"].values()))["achieved"], 1))
    used = {k: r["utilization"][v]["used"] for k, v in dict(lookup_tables="TRELLIS_COMB", flip_flops="TRELLIS_FF", multipliers="MULT18X18D").items()}; return mhz, used

if __name__ == "__main__":
    BUILD.mkdir(exist_ok=True); out = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp); [real_trades(s, d, tmp) for s, d in BUSIEST.items()]
        for name, (top, bits) in CIRCUITS.items():
            print(name); best = name in ("damped", "regression, 2 bits per cycle"); checks = {"made-up trades": check(top, bits)}
            if best: checks |= {f"{s} {d}": check(top, bits, tmp / f"{s}.txt", tmp / f"{s}.bin") for s, d in BUSIEST.items()} | {"made-up trades, after synthesis": check(top, bits, 20_000, after=True)}
            mhz, used = build(top, bits); cycles = checks["made-up trades"]["cycles"]; ns = {g: round(1000 * cycles / statistics.median(x), 1) for g, x in mhz.items()}
            out[name] = dict(cycles=cycles, mhz_by_speed_grade=mhz, ns_from_trade_to_forecast=ns, **used, checks=checks); print(f"  {cycles} cycles, {statistics.median(mhz[8])} MHz, {ns[8]} ns (grade 8), {ns[6]} ns (grade 6), {used}", flush=True)
    version = lambda n: re.search(r"(Yosys|nextpnr-)[ ]?[\d.]+", tool(n, "--version"))[0]
    runlog.save("17_chip", dict(chip="Lattice ECP5 LFE5U-45F, CABGA554", placements=len(SEEDS), yosys=version("yosys"), nextpnr=version("nextpnr-ecp5")), circuits=out)
