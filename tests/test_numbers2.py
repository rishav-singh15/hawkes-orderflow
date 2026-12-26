"""Part 2: the numbers in the README, the second paper, the talk and the chip page have to be the ones in results/."""
import re, statistics
import numpy as np
import pytest
from hawkesflow import evaluate as ev, runlog
from hawkesflow.data import ROOT
from neuralflow.fake import gain_of_a_fast_memory

FAKE, BOX, SEPTEMBER, MODELS, NS, BITS, CHIP = (runlog.load(n) for n in ("11_fake_markets", "12_open_the_box", "13_settings", "14_all_models", "15_timing_Linux_x86_64", "16_fixed_point", "17_chip"))
NS, R2, TESTS, COINS = {n: r["latency"] for n, r in NS["ns_per_trade"].items()}, MODELS["r2"], MODELS["comparisons"], ("BTCUSDT", "ETHUSDT")
words = lambda file: " ".join((ROOT / file).read_text().split())                  # line breaks do not matter
plain = lambda line: line.replace(r"\textbf{", "").replace("$", "").replace("*", "").replace("−", "-").replace(",", "")
numbers = lambda text: re.findall(r"-?\d+(?:\.\d+)?", plain(text))
def row(file, label, enough=2): return next(line.split(label)[1] for line in (ROOT / file).read_text().splitlines() if label in line and line.count("0.") >= enough)

@pytest.mark.parametrize("label, model, engine", [("Regression of Part 1", "3 ms | regression", "regression"), ("Damped regression, differences only", "0 ms | differences only", "differences"), ("Damped regression, ratios and differences", "0 ms | damped", "damped"),
    ("Small network", "0 ms | net", "net"), ("Boosted trees", "0 ms | trees", "trees"), ("GRU", "0 ms | gru", "gru"), ("Neural Hawkes process", "0 ms | neural", "neural")])
@pytest.mark.parametrize("file", ["README.md", "report/paper2.tex"])
def test_the_race(file, label, model, engine):
    btc, eth, ns = numbers(row(file, label + " &" * file.endswith("tex")))[:3]; assert (btc, eth) == tuple(f"{R2[c][model]:.4f}" for c in COINS) and ns == f"{NS[engine]:.0f}"

@pytest.mark.parametrize("label, how", [("Every trade counts 1 &", "every trade"), ("Every burst counts 1 &", "bursts once"), ("Logarithm of the trades per second &", "log per second"), ("A trade counts $1/(1+r)$ &", "damped, 262 ms")])
def test_four_ways_to_count(label, how):
    want = [f"{BOX['by_coin'][c]['lines'][how][k]:.3f}" for c in COINS for k in ("ratios", "differences", "both")]; assert numbers(row("report/paper2.tex", label)) == want

@pytest.mark.parametrize("file", ["chip/README.md", "report/paper2.tex"])
def test_the_two_circuits(file):
    a, b = (CHIP["circuits"][n] for n in ("regression, 2 bits per cycle", "damped")); text = plain((ROOT / file).read_text())
    find = lambda label: next(numbers(line.split(label)[1]) for line in text.splitlines() if label in line)
    assert find("Clock cycles")[-2:] == [str(x["cycles"]) for x in (a, b)] and not any(c["outputs_that_differ"] for x in CHIP["circuits"].values() for c in x["checks"].values())
    assert find("From a trade to its forecast" if "README" in file else "Time")[:2] == [f"{x['ns_from_trade_to_forecast']['8']:.0f}" for x in (a, b)]
    mhz = re.search(r"(\d+)\\?\s*MHz[ |&]+(\d+)", text); assert mhz.groups() == tuple(str(int(statistics.median(x["mhz_by_speed_grade"]["8"]) + 0.5)) for x in (a, b))      # 146.5 is 147
    for x in (a, b): assert str(x["lookup_tables"]) in text and str(x["flip_flops"]) in text

def test_the_two_by_two():
    """The table in the paper: every trade counted, then every burst once. The likelihood network without the noise of its simulation, and with it in the caption."""
    rows = {"Classic Hawkes & likelihood": "classic, likelihood", "Neural Hawkes & likelihood": "neural, likelihood, endless futures"}; text = (ROOT / "report/paper2.tex").read_text().splitlines()
    for label, model in rows.items():
        i = next(k for k, line in enumerate(text) if label in line)
        for line, name in ((text[i], model), (text[i + 1], model.split(",")[0] + ", forecast")): assert numbers(line) == [f"{R2[c][f'{g} ms | {name}']:.4f}" for g in (0, 10) for c in COINS], name
    noisy = [f"{R2[c][f'{g} ms | neural, likelihood']:.4f}" for g in (0, 10) for c in COINS]; assert "With it they are {}, {}, {} and {}.".format(*noisy) in words("report/paper2.tex")

def test_the_log_has_the_same_numbers():
    """Entry 21, with three digits, and the measured times in entry 22."""
    rows = {"| Classic Hawkes | likelihood |": "classic, likelihood", "| Neural Hawkes | likelihood, without the noise of its simulation |": "neural, likelihood, endless futures"}; log = (ROOT / "report/log.md").read_text().splitlines()
    for label, model in rows.items():
        i = next(k for k, line in enumerate(log) if label in line)
        for line, name in ((log[i], model), (log[i + 1], model.split(",")[0] + ", forecast")): assert numbers(line)[-4:] == [f"{R2[c][f'{g} ms | {name}']:.3f}" for g in (0, 10) for c in COINS], name
    for label, model in {"Regression of Part 1": "3 ms | regression", "Damped regression, differences only": "0 ms | differences only", "Damped regression": "0 ms | damped", "Small network": "0 ms | net", "Boosted trees": "0 ms | trees", "GRU": "0 ms | gru",
                         "Neural Hawkes process, average of three runs": "0 ms | neural"}.items():
        assert f"| {label} | " + " | ".join(f"{R2[c][model]:.3f}" for c in COINS) + " |" in log, label
    for label, engine in {"Regression of Part 1 | 30": "regression", "Damped regression, differences only | 15 to 20": "differences", "Damped regression | 35": "damped", "Small network | 60 to 80": "net", "GRU | 500": "gru", "Neural Hawkes process | 500": "neural", "Trees | 2,000 to 5,000": "trees"}.items():
        assert f"| {label} | {NS[engine]:,.0f} |" in log, label

def test_sentences_of_part_two():
    """Rebuilt from the result files, word for word."""
    paper, readme, tex = words("report/paper2.tex"), words("README.md"), lambda x: f"{x:.0f}\\%"
    r = {c: lambda n, c=c: R2[c][n] for c in COINS}; gain = lambda c, a, b: 100 * (r[c](a) / r[c](b) - 1); CL, CF, NL, NF = "0 ms | classic, likelihood", "0 ms | classic, forecast", "0 ms | neural, likelihood, endless futures", "0 ms | neural, forecast"
    btc, eth = COINS; goal, form = ([(gain(c, *x), gain(c, *y)) for c in COINS] for x, y in (((CF, CL), (NF, NL)), ((NL, CL), (NF, CF))))
    merged = [(gain(c, "10 ms | classic, forecast", "10 ms | classic, likelihood"), gain(c, "10 ms | neural, forecast", "10 ms | neural, likelihood, endless futures")) for c in COINS]
    for cost, low, high in ((btc, 0.17, 0.23), (eth, 0.29, 0.37)):                                                    # "a fifth on Bitcoin and a third on Ether", for both forms
        assert all(low < 1 - r[cost](a) / r[cost](b) < high for a, b in ((CL, CF), (NL, NF)))
    neural, damped, half = "neural instead of the regression of Part 1", "damped instead of the regression of Part 1", "neural instead of damped"; percent = lambda q, c: TESTS[c][q]["gain_in_percent"]
    share = [percent(damped, c) / percent(neural, c) for c in COINS]; assert all(0.45 < s < 0.65 for s in share)      # "about half of what it knows"
    days = {c: MODELS["loss_per_day"][c] for c in COINS}; assert all(a < b for c in COINS for a, b in zip(days[c]["0 ms | neural"], days[c]["3 ms | regression"]))
    drawn = [100 * (sum(BOX["by_coin"][c]["drawn_by_the_data"][f]["r2"]["free"] for c in COINS) / sum(BOX["by_coin"][c]["drawn_by_the_data"][f]["r2"]["formula"] for c in COINS) - 1) for f in ("262 ms", "524 ms")]
    chosen = [BOX["by_coin"][c]["chosen_by_the_likelihood"]["262 ms"] for c in COINS]; runs, levels, powers = FAKE["runs"], FAKE["config"]["split"], np.array(FAKE["config"]["half_lives"])
    mean = lambda f: np.array([np.mean([f(x) for x in runs if x["split"] == s]) for s in levels]); pieces = 100 * mean(lambda x: x["share"]); most = lambda k: mean(lambda x: np.array(x["gain_by_half_life"])[k].max()); at = np.linspace(0.05, pieces.max(), 100_000)
    flip = at[np.argmax(np.interp(at, pieces, most(powers <= 16)) > np.interp(at, pieces, most(powers >= 18)))]; formula = at[np.argmax(gain_of_a_fast_memory(at / 100, 3.15) > 0.09)]; last = {k: np.mean([x["r2"][k] for x in runs if x["split"] == levels[-1]]) for k in runs[0]["r2"]}
    for claim in (
        rf"improves the classic model by {tex(goal[0][0])} on Bitcoin and the neural one by {tex(goal[0][1])}. On Ether it is {tex(goal[1][0])} and {tex(goal[1][1])}.", rf"The freer form brings {tex(form[0][0])} and {tex(form[0][1])} on Bitcoin, {tex(form[1][0])} and {tex(form[1][1])} on Ether",
        rf"It then brings {tex(merged[0][0])} and {tex(merged[0][1])} on Bitcoin, {tex(merged[1][0])} and {tex(merged[1][1])} on Ether", rf"beats our earlier regression by {tex(percent(neural, btc))} and {tex(percent(neural, eth))}, in {NS['neural']:.0f}\,ns per trade instead of {NS['regression']:.0f}",
        rf"gains {percent(half, btc):.1f}\% on Bitcoin and {percent(half, eth):.1f}\% on Ether", rf"At {flip:.1f}\% it changes its mind", rf"had said {formula:.1f}\%", f"$R^2$ is {last['one_forecast']:.3f}, and someone who knows the true process gets {last['truth']:.3f}",
        f"collapsing, to {last['five_likelihood']:.3f}", f"That gives {last['merged_likelihood']:.3f}, nearly everything there is", rf"gain only {min(drawn):.0f} to {max(drawn):.0f}\% over it", f"it takes {chosen[0]['r0']:.2f} for Bitcoin and {chosen[1]['r0']:.2f} for Ether instead of 1",
        f"falls to {chosen[0]['r2']:.3f} and {chosen[1]['r2']:.3f}", rf"this costs {BITS['percent_of_r2_lost_together']:.1f}\% of the $R^2$", f"one decision in {1 / (np.array(runlog.load('11_burst_sizes')['counts'])[10:].sum() / np.array(runlog.load('11_burst_sizes')['counts'])[1:].sum()):.0f} comes in ten pieces or more"):
        assert claim in paper, claim
    assert f"beats the regression of Part 1 by {percent(neural, btc):.0f}% and {percent(neural, eth):.0f}%, but it takes {NS['neural']:.0f} ns" in readme and f"and that takes {NS['damped']:.0f} ns" in readme
    assert f"starts to mislead once {flip:.1f}% of all trades" in readme and f"The right goal brings {goal[0][0]:.0f}% on Bitcoin and {goal[1][0]:.0f}% on Ether. The right form brings {form[0][0]:.0f}% and {form[1][0]:.0f}%" in readme

def test_the_plan_for_february_and_its_settings():
    """The nanoseconds in the plan, and the bits of the circuit that the study of September picked."""
    plan = words("report/PREREGISTRATION_2.md"); assert f"the regression of Part 1 takes {NS['regression']:.0f} ns per trade, the damped regression {NS['damped']:.0f} ns and the neural Hawkes process {NS['neural']:.0f} ns" in plan
    d = BITS["design"]; assert f"FixedDamped<{d['Z']}, {d['W']}, {d['D']}, {d['T']}, {d['R']}, {d['M']}, {d['Q']}, 19, 22, 26>" in (ROOT / "chip/testbench.cpp").read_text()
