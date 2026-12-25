"""All figures, drawn only from the files in results/. No market data needed.

python research/experiments/09_figures.py                                     uses my timings
python research/experiments/09_figures.py results/06_timing_Darwin_arm64.json   uses yours"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from hawkesflow import evaluate as ev, final, runlog
from hawkesflow.data import ROOT

OUT = ROOT / "results/figures"
WIDTH = 6.4                                                          # inches, the text width of the paper
HAWKES, REGRESSION, SIMPLE = "#1F5FA8", "#C4571A", "#5F5F5F"         # one colour and one marker per family, in every figure
MARK = {HAWKES: "o", REGRESSION: "s", SIMPLE: "D"}
COINS = {"BTCUSDT": "Bitcoin", "ETHUSDT": "Ether"}
GUIDE = dict(color="#999999", lw=0.8, zorder=0); DASHED = dict(GUIDE, ls=(0, (4, 3)))
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                     "pdf.fonttype": 42, "savefig.dpi": 300})

def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for kind in ("png", "pdf"): fig.savefig(OUT / f"{name}.{kind}", bbox_inches="tight", metadata={"CreationDate": None} if kind == "pdf" else None)
    plt.close(fig); print("results/figures/" + name)

def accuracy_against_time(test, timing):
    """The bars show the gap to the winner. Intervals of the levels would mislead: good and bad days lift and sink all models together."""
    ns = {n: r["latency"] for n, r in timing["ns_per_trade"].items()}; best = final.settings()["b4"]["model"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8), layout="constrained")
    for ax, (coin, title) in zip(axes, COINS.items()):
        loss, constant = test["loss"][f"{coin} 5s"], test["loss_constant"][f"{coin} 5s"]; top = ev.r2(loss[best], constant)
        def draw(names, colour, label, line="-"):
            x = [ns.get(n, ns.get(n[:2])) for n in names]; y = [ev.r2(loss[n], constant) for n in names]
            gaps = [ev.bootstrap_r2_gap(loss[n], loss[best], constant)[1] for n in names]
            ax.vlines(x, [top + g[0] for g in gaps], [top + g[1] for g in gaps], color=colour, lw=1, alpha=0.5)
            ax.plot(x, y, ls=line, marker=MARK[colour], color=colour, ms=4.5, lw=1.2, label=label); return x, y
        ladder = lambda k: [n for n in loss if n.startswith(k)]
        draw(ladder("B4:"), REGRESSION, "Regression, 2 to 7 memories"); draw(["H1:1", *ladder("H2:")], HAWKES, "Hawkes, 1 to 7 memories")
        simple = [n for n in loss if n[:2] in ("B1", "B2", "B3")]
        for n, a, b in zip(simple, *draw(simple, SIMPLE, "Simple baselines", "none")):
            text, side = {"B1": ("last five seconds", 1), "B2": ("moving rate", -1), "B3": ("VAR", 1)}[n[:2]]
            ax.annotate(text, (a, b), (6 * side, 0), textcoords="offset points", color=SIMPLE, fontsize=7.5, va="center", ha="left" if side > 0 else "right")
        ax.axhline(top, **DASHED); ax.annotate(f"three memories, {ns[best]:.0f} ns", (ns[best], top), (0, 17), textcoords="offset points", ha="center", va="bottom",
                                               color=REGRESSION, fontsize=7.5, arrowprops=dict(arrowstyle="-", color=REGRESSION, lw=0.8, shrinkB=3))
        ax.set(title=title, xlabel="Time from a trade to its forecast (ns)", xlim=(0, 1.2 * max(ns.values()))); ax.margins(y=0.05)
        ax.set_ylim(top=ax.get_ylim()[1] + 0.15 * np.ptp(ax.get_ylim()))                                    # room for the label
    axes[0].set_ylabel("Out-of-sample R², locked days")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3); save(fig, "1_accuracy_against_time")

def three_comparisons(test):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.9), layout="constrained", sharex=True, sharey=True)
    for ax, (coin, title) in zip(axes, COINS.items()):
        for k, c in enumerate(test["confirmatory"][coin].values()):
            lo, hi = (100 * v / c["rival_r2"] for v in c["interval"])
            ax.plot([lo, hi], [-k, -k], color=HAWKES, lw=1.6); ax.plot(c["gain_in_percent"], -k, MARK[HAWKES], color=HAWKES, ms=5)
        ax.axvline(0, **GUIDE); ax.axvline(10, **DASHED); ax.set(title=title, ylim=(-2.6, 0.6)); ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([0, -1, -2], [f"against the {name}" for name in test["confirmatory"][coin]])
    fig.supxlabel("Gain of Hawkes in R², in % of the rival's R²", fontsize=8); save(fig, "2_three_comparisons")

def the_puzzle(runs):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.0), layout="constrained", sharex=True)
    for j, (coin, title) in enumerate(COINS.items()):
        r = runs[coin]; names = [n for n in r["r2"] if n.startswith("H1")]
        x = [2.0 ** int(n.split("^")[1].split()[0]) / 1e3 for n in names]                # half-life in ms
        for ax, y in zip(axes[:, j], ([r["loglik_per_event_unseen"][n] for n in names], [r["r2"][n] for n in names])):
            ax.plot(x, y, "o-", color=HAWKES, ms=3.5, lw=1.2); ax.axvline(x[int(np.argmax(y))], **DASHED); ax.margins(0.06)
        axes[0, j].set(title=title); axes[1, j].set(xlabel="Half-life of the only memory", xscale="log")
        axes[1, j].set_xticks([1, 10, 100, 1000], ["1 ms", "10 ms", "0.1 s", "1 s"]); axes[1, j].minorticks_off()
    axes[0, 0].set_ylabel("Log-likelihood\nper trade"); axes[1, 0].set_ylabel("Forecast R²"); save(fig, "3_likelihood_against_forecast")

def bursts(runs):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.3), layout="constrained")
    for ax, (coin, title) in zip(axes, COINS.items()):
        r = runs[coin]; gaps = [0.03, *map(float, r["r2_by_burst_gap_ms"])]              # "none" sits at 0.03 on the log axis
        for name, colour, label in (("B4", REGRESSION, "Regression, five memories"), ("H2", HAWKES, "Hawkes, five memories"), ("B2 4.2 s", SIMPLE, "Moving rate, 4.2 s")):
            ax.plot(gaps, [r["r2"][name], *(v[name] for v in r["r2_by_burst_gap_ms"].values())], marker=MARK[colour], ls="-", color=colour, ms=4, lw=1.2, label=label)
        ax.set(title=title, xscale="log", xlabel="Same-side trades closer than this count once (ms)"); ax.margins(0.06)
        ax.set_xticks(gaps, ["none", "0.1", "0.3", "1", "3", "10", "100"]); ax.minorticks_off()
    axes[0].set_ylabel("Forecast R²"); fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3); save(fig, "4_bursts")

def fewer_bits(study):
    names = dict(Z="Bits of a memory", W="Bits of a weight", D="Bits of a decay", Q="Bits of a division", T="Clock ticks per\nhalf-life, 2ⁿ")
    fig, axes = plt.subplots(1, 5, figsize=(WIDTH, 2.1), layout="constrained", sharey=True)
    for ax, (k, title) in zip(axes, names.items()):
        for model, colour, label in (("b4", REGRESSION, "Regression, three memories"), ("hawkes", HAWKES, "Hawkes, four memories")):
            lost = {int(b): max(v, 0.001) for b, v in study["percent_of_r2_lost_one_cut_at_a_time"][model][k].items()}; chosen = study["design"][model][k]
            ax.plot(list(lost), list(lost.values()), marker=MARK[colour], color=colour, ms=3.5, lw=1.2, label=label)
            ax.plot(chosen, lost[chosen], MARK[colour], ms=8, mfc="none", mec=colour, mew=1)
        ax.axhline(study["config"]["budget_percent"] / len(names), **DASHED); ax.set(xlabel=title, yscale="log"); ax.margins(x=0.1)
        ax.set_xticks(sorted(lost), ["" if b in (10, 14) and k != "T" else b for b in sorted(lost)])         # no room for every number
    axes[0].set_ylabel("R² lost (%)"); axes[0].set_yticks([0.001, 0.01, 0.1, 1, 10, 100], ["≤0.001", "0.01", "0.1", "1", "10", "100"]); axes[0].minorticks_off()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2); save(fig, "5_fewer_bits")

def fit_check(raw, merged):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8), layout="constrained")
    for ax, (coin, title) in zip(axes, COINS.items()):
        for r, colour, mark, label in ((raw[coin], SIMPLE, "^", "every trade counts"), (merged[coin], HAWKES, "o", "bursts count once")):
            q = r["qq_last_day"]; ax.plot(q["wanted"], (np.array(q["buys"]) + q["sells"]) / 2, mark, color=colour, ms=2.5, label=label)
        ax.plot([0, 7], [0, 7], **GUIDE); ax.set(title=title, xlabel="Rescaled gap if the model were true"); ax.margins(0.04)
    axes[0].set_ylabel("Rescaled gap in the data"); fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, markerscale=1.8)
    save(fig, "6_fit_check")

if __name__ == "__main__":
    timing = json.loads(Path(sys.argv[1]).read_text()) if len(sys.argv) > 1 else runlog.load("06_timing_Linux_x86_64")
    test = runlog.load("07_final_test"); each = lambda name: {c: runlog.load(name.format(c)) for c in COINS}
    accuracy_against_time(test, timing); three_comparisons(test)
    the_puzzle(each("03_hawkes_{}")); bursts(each("04_puzzle_{}")); fewer_bits(runlog.load("08_fixed_point_validation"))
    fit_check(each("03_hawkes_{}"), each("03_hawkes_{}_burst10ms"))
