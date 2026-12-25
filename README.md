# hawkes-orderflow

**How much Hawkes complexity is worth its latency when you forecast order flow seconds ahead?**

On an exchange, trades come in bursts: one sets off others. A Hawkes process is the textbook model for that. This project tests it on
one plain job. Will buyers or sellers lead over the next five seconds, and how many nanoseconds does it take to say so?

**The answer.** On 61 days that stayed locked until the plan was fixed, a Hawkes model clearly beat the usual simple baselines. But a small
regression on the same kind of fading trade counts forecast just as well in less time, so for this job the Hawkes machinery is not worth it.

![Accuracy against time for every model](results/figures/1_accuracy_against_time.png)

*Higher is more accurate, further left is faster. Each line adds memories. A memory is a running count of buys and sells in which old trades
fade away, some quickly and some slowly. The bars are 95% intervals for the gap to the recommended model (dashed line).*

| Model | R², Bitcoin | R², Ether | ns per trade |
|---|---:|---:|---:|
| Constant guess | 0 | 0 | |
| Last five seconds | 0.0790 | 0.0303 | 18 |
| Moving rate, one half-life | 0.0959 | 0.0412 | 26 |
| VAR, 32 lags | 0.1018 | 0.0452 | 59 |
| **Regression, three memories** | **0.1133** | **0.0573** | **30** |
| Hawkes, one memory | 0.0998 | 0.0435 | 30 |
| Hawkes, four memories | 0.1119 | 0.0575 | 37 |
| Hawkes, refitted every hour | 0.1121 | 0.0584 | 40 |

*1 October to 30 November 2026, Binance spot. The forecast is (buys − sells) / (buys + sells) over the next 5 seconds, and R² is the share
of its ups and downs that a model explains. A VAR is a straight-line forecast from the counts of the last steps. The time runs from a trade
to the new forecast, on one core of a cloud machine (Intel Xeon, 2.1 GHz).*

An R² of 0.11 may look small. For the next five seconds of a market it is a clear signal. It is still not a trading strategy: fees, spreads and
queues are not in here.

## What came out on the way

- **The better likelihood gave the worse forecast.** Left to its likelihood, a Hawkes model picks a memory of 2 to 4 milliseconds, because
  explaining the bursts is where it gains most. For the next five seconds that is useless. A memory of 4 seconds has a far worse likelihood and
  forecasts about 40 times better.
- **One preparation step mattered more than the choice of model.** Counting same-side trades within 10 milliseconds as one took Hawkes from
  losing against a moving average to matching the regression.
- **It needs very little precision.** With 26-bit counts and a decay table of four numbers, the regression loses 0.04% of its R².

The [paper](report/paper.pdf) has the whole story in eight pages. The [log](report/log.md) has every guess made before a run, including the wrong
ones, and [decisions.md](report/decisions.md) has the reason for each choice.

## Limits

- One exchange, two coins that move together, half a year.
- Trades only. The order book probably knows more.
- The plan was fixed on the same computer, minutes before the test, and this public repo starts after it. So the order cannot be checked from
  outside, and the tag `prereg-v1` here is for January only. The frozen code can be run again in February on January 2027, days that
  did not exist when it was written. That will be the better proof.
- The [hardware version](hls/README.md) was checked in simulation. It has not been synthesised and never ran on a chip.

## Run it

You need Python 3.10 to 3.14 and a C++ compiler (on a Mac: `xcode-select --install`). This installs everything into the project folder, runs
the tests and does a small run on real trades. It takes about five minutes, depending on how fast it can download 300 MB.

```bash
bash scripts/check.sh
```

If you want more:

```bash
source .venv/bin/activate

# your own nanoseconds (0.1 GB of trades), and the chart with them
python research/experiments/06_timing.py
python research/experiments/09_figures.py results/06_timing_Darwin_arm64.json

# every number from nothing: 4 GB of trades, then an hour and a half on two slow cores
bash scripts/run_all.sh

# the second test, on January 2027, once February has come
python research/experiments/07_final_test.py fresh
```

## Where things are

| Folder | What is in it |
|---|---|
| `research/hawkesflow/` | The library: data, model, forecasters, scoring |
| `research/experiments/` | One script per question, numbered in the order they were asked |
| `engine/` | C++ engines for every model, checked against Python on every step |
| `hls/` | The recommended model as a hardware function, and how ready it is |
| `results/` | One small file per run with its settings, its time and its numbers |
| `report/` | Paper, plan for the locked days, log, decisions, reading notes |
| `tests/` | The maths against known answers, and a check that no model can see the future |

## Where it comes from

This replaces two college repos of mine, a Hawkes model for market crashes and its Verilog version. The old
code of this repo is kept under the tag `v0-college`. Going back to it, I found that the headline accuracy of 68.5% was close to what always
guessing "crash" gets (64.4%), and that part of the trouble was in the scoring. Most of the rules here exist because I broke them there.

If you find a mistake, please open an issue.

Data: [Binance Vision](https://data.binance.vision), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Not
affiliated with or endorsed by Binance. The code is under the [MIT licence](LICENSE). The results and texts are derived from that data, so they
are under [CC BY-NC-SA 4.0](results/LICENSE.md).
