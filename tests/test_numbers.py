"""The numbers in the README and the paper have to be the ones in results/. If a rerun changes them, these tests say where."""
import re
import numpy as np
import pytest
from hawkesflow import evaluate as ev, runlog
from hawkesflow.data import ROOT

TEST, TIMING = runlog.load("07_final_test"), runlog.load("06_timing_Linux_x86_64")["ns_per_trade"]
ROWS = {"Last five seconds": ("B1", "B1"), "Moving rate, one half-life": ("B2:22", "B2"), "VAR, 32 lags": ("B3:32", "B3"),
        "Regression, three memories": ("B4:3", "B4:3"), "Hawkes, one memory": ("H1:1", "H1:1"), "Hawkes, four memories": ("H2:4", "H2:4"),
        "Hawkes, refitted every hour": ("H3:5", "H2:5")}                          # model, engine. H3 runs on the engine of H2:5
words = lambda file: " ".join((ROOT / file).read_text().split())                  # line breaks do not matter

@pytest.mark.parametrize("label", ROWS)
@pytest.mark.parametrize("file", ["README.md", "report/paper.tex"])
def test_results_table(file, label):
    row = next(line for line in (ROOT / file).read_text().splitlines() if label in line and line.count("0.") >= 2)
    btc, eth, ns = re.findall(r"\d+(?:\.\d+)?", row.split(label)[1]); model, engine = ROWS[label]
    assert btc == f"{TEST['r2']['BTCUSDT 5s'][model]:.4f}" and eth == f"{TEST['r2']['ETHUSDT 5s'][model]:.4f}"
    assert ns == f"{TIMING[engine]['latency']:.0f}"

def test_sentences_that_carry_the_argument():
    """Rebuilt from the result files, word for word."""
    btc, eth = (TEST["confirmatory"][c] for c in ("BTCUSDT", "ETHUSDT")); simple, best, same = btc
    loss = lambda c, m: np.array(TEST["loss"][c + " 5s"][m]); ahead = lambda c: int((loss(c, "H2:4") < loss(c, "B3:32")).sum())
    gain = lambda t: f"{t['gain']:.3f}"; between = lambda t: f"({t['interval'][0]:.3f} to {t['interval'][1]:.3f})"
    constant = np.array(TEST["loss_constant"]["BTCUSDT 5s"]); level = ev.bootstrap_r2_gap(loss("BTCUSDT", "B4:3"), constant, constant)[1]
    open_for_hawkes = max(100 * t[k]["interval"][1] / t[k]["rival_r2"] for t in (btc, eth) for k in (best, same))
    bits = [runlog.load(f"08_fixed_point_{part}")["percent_of_r2_lost_together"] for part in ("validation", "test")]
    ks = [np.mean(runlog.load(f"03_hawkes_{c}")["ks_unseen_days_buys_sells"]) for c in ("BTCUSDT", "BTCUSDT_burst10ms", "ETHUSDT", "ETHUSDT_burst10ms")]
    hardware = runlog.load("10_hardware_check")["by_coin"].values()
    report = {c: runlog.load(f"01_data_report_{c}") for c in ("BTCUSDT", "ETHUSDT")}
    close = [100 * np.median([day[r["columns"].index("gaps_under_1ms")] for day in r["days"]]) for r in report.values()]
    paper = words("report/paper.tex")
    for claim in (
        rf"by {btc[simple]['gain_in_percent']:.1f}\% of its $R^2$ on Bitcoin and by {eth[simple]['gain_in_percent']:.0f}\% on Ether",
        f"Hawkes gains {gain(btc[simple])} on Bitcoin {between(btc[simple])} and {gain(eth[simple])} on Ether {between(eth[simple])}",
        f"It is ahead on {ahead('BTCUSDT')} and {ahead('ETHUSDT')} of the {len(TEST['days'])} days",
        f"the corrected $p$-value is {eth[same]['p_holm']:.3f}",
        rf"leaves open for Hawkes is {open_for_hawkes:.1f}\%",
        f"own $R^2$ runs from {level[0]:.3f} to {level[1]:.3f}",
        rf"costs {bits[0]['b4']:.1f}\% of $R^2$ in September and {bits[1]['b4']:.2f}\% on the locked days",
        f"is {ks[0]:.3f} on Bitcoin and {ks[2]:.3f} on Ether, on days that the model had not seen",
        f"on merged trades it is {ks[1]:.3f} and {ks[3]:.3f}",
        rf"{close[0]:.0f}\% of the Bitcoin trades and {close[1]:.0f}\% of the Ether trades come less than a millisecond after",
        f"on each of {sum(h['trades'] for h in hardware) / 1e6:.1f} million real trades"):
        assert claim in paper, claim
    assert f"the regression loses {bits[1]['b4']:.2f}% of its R²" in words("README.md")
    assert not any(h["outputs_that_differ"] for h in hardware)

@pytest.mark.parametrize("change, of", [
    (r"Merge same-side trades less than 1\,ms apart", "1. bursts under 1 ms merged: H2"), ("Refit every hour on the last 2 hours", "H3 last 2 h"),
    ("Fit the weights on the next step's counts", "3. weights fitted on the counts"),
    ("Divide the expected difference by the recent volume", "4. difference over recent volume: H2")])
def test_table_of_the_four_causes(change, of):
    gains = []
    for coin in ("BTCUSDT", "ETHUSDT"):
        plain = runlog.load(f"03_hawkes_{coin}")["r2"]; tried = runlog.load(f"04_puzzle_{coin}")["gain_over_h2"]
        gains.append(tried[of]["gap"] if of in tried else plain[of] - plain["H2 5 starter"])
    assert f"{change} & ${gains[0]:+.3f}$ & ${gains[1]:+.3f}$" in words("report/paper.tex")

def test_the_locked_days_give_the_same_numbers_again():
    again = runlog.load("07_final_test_again"); assert TEST["days"] == again["days"]
    for run, r2 in TEST["r2"].items():
        for model, value in r2.items(): assert abs(value - again["r2"][run][model]) <= 2e-5, (run, model)
