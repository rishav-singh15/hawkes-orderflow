"""The final line-up: every model of the plan, with the settings the validation days chose (config/final.yaml)."""
from collections import deque
import yaml
from . import forecasters as fc
from .data import ROOT, merge_bursts
from .evaluate import walk
from .export import engine_weights
from .fits import Fitter

RUNGS = [k for k in fc.LADDER if k > 1]

def settings():
    return yaml.safe_load((ROOT / "config/final.yaml").read_text())

def line_up(cfg):
    """{model name: its burst gap in ms}, from the cheapest kind to the most elaborate."""
    out = {cfg[f]["model"]: cfg[f]["burst_gap_ms"] for f in ("B1", "B2", "B3")}
    out |= {f"B4:{k}": cfg["b4"]["burst_gap_ms"] for k in RUNGS}
    return out | {n: cfg["hawkes"]["burst_gap_ms"] for n in (same_memories(cfg), "H1:1", *(f"H2:{k}" for k in RUNGS), "H3:5")}

def same_memories(cfg):
    """The regression on exactly the memories of the chosen Hawkes model: same rung, same burst gap."""
    return "B4*:" + cfg["hawkes"]["model"].partition(":")[2]

def by_gap(line):
    """The same names grouped by burst gap, because each gap needs its own pass over the trades."""
    return {gap: [n for n, g in line.items() if g == gap] for gap in sorted(set(line.values()))}

def powers_for(names):
    """All half-lives these models read."""
    ladder = {p for n in names if n[:2] in ("B4", "H1", "H2", "H3") for p in fc.LADDER[int(n.partition(":")[2])]}
    return sorted(ladder | {int(n[3:]) for n in names if n[:2] == "B2"} or {22})

def tag(gap):
    return f"-burst{gap}ms" if gap else ""

def weights_by_day(symbol, dates, first, unlock=False):
    """For each day from `first` on: its date, the engine weights learned from the days before it, and the targets.
    H3 and B4* are left out: they run on the same engines as H2 and B4, with other weights."""
    cfg = settings(); line = {n: g for n, g in line_up(cfg).items() if n[:2] != "H3" and "*" not in n}; groups = by_gap(line)
    walks = [walk(symbol, dates, 5.0, powers_for(names), unlock, Fitter(symbol, **fc.fits_needed(names), tag=tag(gap)), merge_bursts(gap))
             for gap, names in groups.items()]
    past = {gap: deque(maxlen=cfg["days_of_history"]) for gap in groups}
    for i, todays in enumerate(zip(*walks)):
        if i >= first:
            w = {}
            for (gap, names), today in zip(groups.items(), todays):
                w |= engine_weights({n: fc.build(n) for n in names}, line, list(past[gap]), today)
            yield todays[0].date, w, todays[0].y
        for gap, today in zip(groups, todays): past[gap].append(today)
