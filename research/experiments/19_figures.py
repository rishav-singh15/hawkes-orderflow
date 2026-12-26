"""The figures of Part 2, drawn only from the files in results/. No market data needed.

python research/experiments/19_figures.py                                      uses my timings
python research/experiments/19_figures.py results/15_timing_Darwin_arm64.json   uses yours"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); part1 = __import__("09_figures")
from hawkesflow import evaluate as ev, runlog
from neuralflow.fake import gain_of_a_fast_memory, market

plt, save, WIDTH, COINS, GUIDE, DASHED, HAWKES, REGRESSION, SIMPLE = (getattr(part1, n) for n in ("plt", "save", "WIDTH", "COINS", "GUIDE", "DASHED", "HAWKES", "REGRESSION", "SIMPLE"))
NETWORK, DAMPED = "#7B3F98", "#1E7B4F"                               # the two new families
MARK = part1.MARK | {NETWORK: "^", DAMPED: "P"}

def a_burst():
    """For the talk: what a burst looks like. The trades are from a fake market, so nothing of the exchange's data is shown."""
    _, _, t, side = market(0.12, runlog.load("11_burst_sizes")["counts"], seed=4, days=1)[0]; same = (np.diff(t) < 0.005) & (np.diff(side) == 0); edge = np.flatnonzero(np.diff(np.r_[False, same, False].astype(int))); start, end = edge[::2], edge[1::2]
    size = end - start + 1; pick = np.flatnonzero((size >= 9) & (size <= 14))[3]; now = t[start[pick]] + 4.0; fig, axes = plt.subplots(2, 1, figsize=(3.9, 2.7), layout="constrained"); a, b = axes; first = t[start[pick]]
    for ax, left, right, unit, shift in ((a, now - 10, now + 5, 1.0, now), (b, first - 0.008, first + 0.022, 1000.0, first)):
        k = (t > left) & (t < right); x = (t[k] - shift) * unit
        for s, colour, word in ((0, NETWORK, "buys"), (1, REGRESSION, "sells")): ax.vlines(x[side[k] == s], 0, 1 if s == 0 else -1, color=colour, lw=1, label=word)
        ax.axhline(0, color="#999999", lw=0.6); ax.set(yticks=[], xlim=((left - shift) * unit, (right - shift) * unit)); ax.spines["left"].set_visible(False)
    a.set(ylim=(-1.9, 1.9), title="Fifteen seconds of trades", xlabel="Seconds from now"); a.axvspan(0, 5, color="#EFEFEF", zorder=0); a.text(2.5, 1.45, "who will lead here?", ha="center", va="center"); a.legend(loc="upper left", ncols=2, handlelength=1, borderaxespad=0)
    a.annotate(f"{size[pick]} trades in one", (-4.0, -1.05), (-4.0, -1.55), ha="center", va="center", arrowprops=dict(arrowstyle="-", color="#6B6B6B", lw=0.6)); b.set(ylim=(-1.15, 1.15), title="Thirty milliseconds of it", xlabel="Milliseconds from the first piece"); save(fig, "11_a_burst")

def fake_markets(d):
    """Left: the forecast. Right: what one memory gains in likelihood, a short one and a long one."""
    runs, levels, powers = d["runs"], d["config"]["split"], np.array(d["config"]["half_lives"]); mean = lambda f: np.array([np.mean([f(r) for r in runs if r["split"] == s]) for s in levels])
    share = 100 * mean(lambda r: r["share"]); short, long = np.flatnonzero(powers <= 16), np.flatnonzero(powers >= 18)
    fast, slow = (mean(lambda r: np.array(r["gain_by_half_life"])[k].max()) for k in (short, long)); x = np.linspace(0.05, share.max(), 800); flip = x[np.argmax(np.interp(x, share, fast) > np.interp(x, share, slow))]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.9), layout="constrained")
    for name, colour, mark, line, label in (("truth", "#CFCFCF", "", "-", "knows the true process"), ("merged_likelihood", HAWKES, "D", "-", "likelihood, bursts counted once"),
                                            ("five_forecast", REGRESSION, "s", "-", "five memories, trained on the forecast"), ("five_likelihood", HAWKES, "o", "--", "five memories, likelihood"), ("one_likelihood", HAWKES, "v", ":", "one memory, likelihood")):
        a.plot(share, mean(lambda r: r["r2"][name]), marker=mark, ls=line, color=colour, ms=4, lw=5 if name == "truth" else 1.2, label=label)
    a.set(title="The forecast", ylabel="Forecast R²"); b.set(title="The likelihood", ylabel="Gain per trade (nats)", yscale="symlog"); b.set_yscale("symlog", linthresh=0.1, linscale=0.5)
    b.plot(share, fast, "v-", color=HAWKES, ms=4, lw=1.2, label="best memory below 0.1 s"); b.plot(share, slow, "o--", color=SIMPLE, ms=4, lw=1.2, label="best memory above 0.2 s")
    rate = np.interp(x, share, mean(lambda r: r["rate"])); b.plot(x, gain_of_a_fast_memory(x / 100, rate), color="#999999", lw=1.2, label="formula for the short one")
    b.set_yticks([0, 0.05, 0.1, 0.5, 1, 2], ["0", "0.05", "0.1", "0.5", "1", "2"]); b.minorticks_off(); b.legend(loc="lower right")
    for ax in (a, b): ax.axvline(flip, **DASHED); ax.set(xlabel="Trades that are later pieces of a split order (%)"); ax.margins(x=0.03)
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=2); save(fig, "7_fake_markets")

def two_by_two(d):
    """Lines that rise: the goal matters. A gap between two lines: the form matters. The dashed ones are nearly flat: without bursts the goal hardly matters."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7), layout="constrained")
    for ax, (coin, title) in zip(axes, COINS.items()):
        r = d["r2"][coin]
        for form, colour in (("neural", NETWORK), ("classic", HAWKES)):
            for gap, line, fill in ((0, "-", colour), (10, (0, (4, 2)), "white")):
                goals = ("likelihood, endless futures" if form == "neural" else "likelihood", "forecast")
                ax.plot([0, 1], [r[f"{gap} ms | {form}, {goal}"] for goal in goals], ls=line, marker=MARK[colour], color=colour, mfc=fill, ms=6, lw=1.3,
                        label=f"{form} Hawkes, {'every trade' if gap == 0 else 'bursts once'}")
        ax.axhline(r["3 ms | regression"], **DASHED, label="regression of Part 1"); ax.set(title=title, xlim=(-0.25, 1.25)); ax.set_xticks([0, 1], ["trained on the\nlikelihood", "trained on the\nforecast"]); ax.margins(y=0.08)
    axes[0].set_ylabel("Out-of-sample R²"); fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3); save(fig, "8_two_by_two")

def inside_the_box(d):
    """Left and middle: how far a burst of n trades moves the forecast. Right: what a trade is worth after r others, drawn by the data and by the formula."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.9), layout="constrained"); n = d["config"]["bursts"]; right = axes[2]
    for ax, (coin, title) in zip(axes, COINS.items()):
        for how, colour, line, label in (("neural Hawkes", NETWORK, "-", "neural Hawkes"), ("damped", DAMPED, "-", "damped regression"), ("every trade", REGRESSION, "-", "every trade counts"), ("bursts once", SIMPLE, "--", "every burst counts once")):
            ax.plot(n, d["by_coin"][coin]["moved_by_a_burst"][how], marker=MARK.get(colour, "D"), ls=line, color=colour, ms=4, lw=1.2, label=label)
        ax.set(title=title, xscale="log", xlabel="Trades in the burst", ylim=(0, 0.54)); ax.set_xticks([1, 3, 10, 30, 100], [1, 3, 10, 30, 100]); ax.minorticks_off(); ax.margins(x=0.05)
    axes[0].set_ylabel("Move of the forecast")
    r = np.geomspace(0.1, 200, 200)
    for coin, mark in (("BTCUSDT", "o"), ("ETHUSDT", "D")):
        x = d["by_coin"][coin]["drawn_by_the_data"]["524 ms"]
        for memory, fill in (("4 s", "#333333"), ("67 s", "white")):                         # only the shape means something, so the first point is put on the formula
            right.plot(x["mean_r"], np.array(x["weight"][memory]) / (1 + x["mean_r"][0]), mark, color="#333333", mfc=fill, ms=4, label=f"{COINS[coin]}, {memory}")
    right.plot(r, 1 / (1 + r), color=DAMPED, lw=1.6, label="1 / (1 + r)"); right.set(title="What a trade is worth", xscale="log", xlabel="Own trades just before it (r)", ylabel="Weight", xlim=(0.09, 500))
    right.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"]); right.minorticks_off(); right.legend(loc="upper right", handlelength=1, handletextpad=0.4, borderaxespad=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4); save(fig, "9_inside_the_box")

def accuracy_against_time(d, timing, old, old_timing):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.1), layout="constrained"); ns = {n: r["latency"] for n, r in timing["ns_per_trade"].items()}; before = {n: r["latency"] for n, r in old_timing["ns_per_trade"].items()}
    # model: its engine, its colour, its name, and on which side of the mark the name stands
    names = {"regression": ("regression", REGRESSION, "regression\nof Part 1", 9), "differences only": ("differences", DAMPED, "differences\nonly", -7), "damped": ("damped", DAMPED, "damped", -7),
             "net": ("net", NETWORK, "small\nnetwork", 7), "trees": ("trees", NETWORK, "trees", -7), "gru": ("gru", NETWORK, "GRU", -7), "neural": ("neural", NETWORK, "neural\nHawkes", 7)}
    for ax, (coin, title) in zip(axes, COINS.items()):
        level = lambda n: ev.r2(old["loss"][f"{coin} 5s"][n], old["loss_constant"][f"{coin} 5s"])
        for models, colour in ((["B2:22", "B3:32"], SIMPLE), (["H1:1", "H2:4"], HAWKES)): ax.plot([before[n[:2] if n[0] == "B" else n] for n in models], [level(n) for n in models], MARK[colour], color=colour, ms=4, alpha=0.6)
        for n, (engine, colour, name, side) in names.items():
            x, y = ns[engine], d["r2"][coin][("3 ms | " if n == "regression" else "0 ms | ") + n]; ax.plot(x, y, MARK[colour], color=colour, ms=6)
            ax.annotate(name, (x, y), (side, 0), textcoords="offset points", ha="left" if side > 0 else "right", va="center", fontsize=7.5, color=colour, linespacing=0.95)
        ax.set(title=title, xscale="log", xlabel="Time from a trade to its forecast (ns)", xlim=(2, 12000)); ax.set_xticks([10, 100, 1000, 10000], ["10", "100", "1,000", "10,000"]); ax.margins(y=0.14)
    axes[0].set_ylabel("Out-of-sample R², October and November"); save(fig, "10_accuracy_against_time")

if __name__ == "__main__":
    timing = json.loads(Path(sys.argv[1]).read_text()) if len(sys.argv) > 1 else runlog.load("15_timing_Linux_x86_64"); models = runlog.load("14_all_models")
    a_burst(); fake_markets(runlog.load("11_fake_markets")); two_by_two(models); inside_the_box(runlog.load("12_open_the_box"))
    accuracy_against_time(models, timing, runlog.load("07_final_test"), runlog.load("06_timing_Linux_x86_64"))
