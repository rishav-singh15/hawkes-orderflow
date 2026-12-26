# hawkes-orderflow

**How much Hawkes complexity is worth its latency when you forecast order flow seconds ahead?**

On an exchange, trades come in bursts: one sets off others. A Hawkes process is the textbook model for that. This project tests it on
one plain job. Will buyers or sellers lead over the next five seconds, and how many nanoseconds does it take to say so?

| | Question | Answer |
|---|---|---|
| [**Part 1**](#part-1-is-hawkes-worth-it) | Is a Hawkes model worth its time? | For this job, no. A small regression on the same kind of fading trade counts forecasts just as well in less time |
| [**Part 2**](#part-2-good-likelihood-poor-forecast) | Why did the model that describes the trades best forecast them worst, and what does fixing that cost? | Because the likelihood is paid per trade, and bursts of split orders bribe it. A neural Hawkes process that is trained on the forecast gains about 30%, in 578 ns. Half of that fits into a formula that takes 42 ns |

## Part 1: is Hawkes worth it?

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

### What came out on the way

- **The better likelihood gave the worse forecast.** Left to its likelihood, a Hawkes model picks a memory of 2 to 4 milliseconds, because
  explaining the bursts is where it gains most. For the next five seconds that is useless. A memory of 4 seconds has a far worse likelihood and
  forecasts about 40 times better.
- **One preparation step mattered more than the choice of model.** Counting same-side trades within 10 milliseconds as one took Hawkes from
  losing against a moving average to matching the regression.
- **It needs very little precision.** With 26-bit counts and a decay table of four numbers, the regression loses 0.04% of its R².

The [paper](report/paper.pdf) has the whole story in eight pages. The [log](report/log.md) has every guess made before a run, including the wrong
ones, and [decisions.md](report/decisions.md) has the reason for each choice.

## Part 2: good likelihood, poor forecast

**When does a model that describes the market better forecast it worse, and what does fixing that cost in nanoseconds?**

**The answer.** When many trades say the same thing. The likelihood is an average over trades, a forecast is an average over time, and a
burst of split orders counts a lot in the first and hardly at all in the second. On real trades, training on the likelihood costs a fifth of
the forecast on Bitcoin and a third on Ether, for a classic and for a neural Hawkes process alike. A neural one that is trained on the
forecast beats the regression of Part 1 by 29% and 33%, but it takes 578 ns. So I opened it. About half of what it
knows fits into one formula, the *damped regression*, and that takes 42 ns. That is the model I would use.

![Accuracy against time, with networks](results/figures/10_accuracy_against_time.png)

*Higher is more accurate, further left is faster, and time grows by ten with every big step. The small faint marks are models of Part 1.*

| Model | R², Bitcoin | R², Ether | ns per trade |
|---|---:|---:|---:|
| Regression of Part 1 | 0.1133 | 0.0573 | 32 |
| Damped regression, differences only | 0.1245 | 0.0605 | 24 |
| **Damped regression, ratios and differences** | **0.1330** | **0.0665** | **42** |
| Small network | 0.1335 | 0.0687 | 127 |
| Boosted trees | 0.1357 | 0.0702 | 4,844 |
| GRU | 0.1449 | 0.0765 | 226 |
| Neural Hawkes process | 0.1461 | 0.0761 | 578 |

*The same task, days and scoring as in Part 1. A GRU is a network that reads the counts second by second. A neural Hawkes process is a
Hawkes model in which a network decides what each trade changes. Networks count with the average of three training runs. The old regression
took 30 ns in the first table. Two nanoseconds are the noise of my clock.*

**These 61 days were open.** Part 1 had used them, and I knew how its models did there. No setting of a new model was chosen on them, but
the clean test is still to come: February 2027, with a [plan](report/PREREGISTRATION_2.md) that is fixed before the month begins.

### What came out on the way

- **There is a tipping point.** In fake markets, where I decide who splits orders, the likelihood starts to mislead once 4.4% of all
  trades are later pieces of a split order. A formula written before the run said 5.6%. In the real data it is a third (Bitcoin) and half
  (Ether).
- **Two things are wrong, not one.** The *goal* makes the model look at the wrong memory. The *form* gives each of thirty pieces the same
  push. Training on the forecast repairs the first. Counting bursts once repairs the second.
- **On real trades both faults are about equally large, and they do not overlap.** The right goal brings 25% on Bitcoin and
  49% on Ether. The right form brings 30% and 52%. And when every burst counts once, the goal hardly matters
  any more. So it was the bursts.
- **About half of what the network knows fits into one line.** A trade counts 1/(1+r), where r is the number of trades that its own side has
  just made. That is the chance a Hawkes model would give to "this trade is a new decision, and no echo". And an imbalance counts more when
  more trades stand behind it.
- **As a circuit the better model is the smaller one.** 48 ns from a trade to its forecast on a small Lattice chip, against 86 ns for the
  regression of Part 1, with open tools and checked bit for bit ([chip/](chip/README.md)).

The [second paper](report/paper2.pdf) has all of it in ten pages, the [talk](report/talk.pdf) in ten minutes, and [why.md](report/why.md) is
the pencil-and-paper part.

## Limits

- One exchange, two coins that move together, half a year.
- Trades only. The order book probably knows more.
- **Part 1.** The plan was fixed on the same computer, minutes before the test, and this public repo starts after it. So the order cannot be checked from
  outside, and the tag `prereg-v1` here is for January only. The frozen code can be run again in February on January 2027, days that
  did not exist when it was written. That will be the better proof.
- **Part 2.** October and November were open days, and the new formula was found by looking at August. February 2027 decides, by the plan behind the tag `prereg-v2`.
- Nothing here ran on a chip. The [first hardware version](hls/README.md) was checked in simulation only. The [circuits of Part 2](chip/README.md) went through synthesis, placement and routing, and their
  speed comes from the tool's model of the chip.

## Run it

You need Python 3.10 to 3.14 and a C++ compiler (on a Mac: `xcode-select --install`). This installs everything into the project folder, runs
the tests and does a small run on real trades. It takes about ten minutes, depending on how fast it can download 500 MB.

```bash
bash scripts/check.sh
```

If you want more:

```bash
source .venv/bin/activate

# your own nanoseconds (0.1 GB of trades), and the chart with them
python research/experiments/06_timing.py
python research/experiments/09_figures.py results/06_timing_Darwin_arm64.json

# every number from nothing. Part 1: 4 GB of trades, then an hour and a half on two slow cores. Part 2: about five hours more
bash scripts/run_all.sh
bash scripts/run_all.sh 2

# the circuits: synthesis, placement, routing, and a check of every output
bash chip/check.sh damped

# the locked tests. Part 1 on January 2027, once February has come. Part 2 on February 2027, from 1 March on
python research/experiments/07_final_test.py fresh
python research/experiments/18_february.py
```

## Where things are

| Folder | What is in it |
|---|---|
| `research/hawkesflow/` | The library of Part 1: data, model, forecasters, scoring |
| `research/neuralflow/` | The library of Part 2: fake markets, neural Hawkes process, its rivals, the damped regression |
| `research/experiments/` | One script per question, numbered in the order they were asked. 00 to 10 are Part 1, 11 to 19 are Part 2 |
| `engine/` | C++ engines for every model, checked against Python on every step |
| `chip/` | Two models as circuits in Verilog, with their speed and size |
| `hls/` | The recommended model of Part 1 as a hardware function, and how ready it is |
| `results/` | One small file per run with its settings, its time and its numbers |
| `report/` | Two papers, two plans for locked days, the talk, log, decisions, the derivation, reading notes |
| `tests/` | The maths against known answers, a check that no model can see the future, and that every number in the texts is the one in `results/` |

## Where it comes from

This replaces two college repos of mine, a Hawkes model for market crashes and its Verilog version. The old
code of this repo is kept under the tag `v0-college`. Going back to it, I found that the headline accuracy of 68.5% was close to what always
guessing "crash" gets (64.4%), and that part of the trouble was in the scoring. Most of the rules here exist because I broke them there.

If you find a mistake, please open an issue.

Data: [Binance Vision](https://data.binance.vision), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Not
affiliated with or endorsed by Binance. The code is under the [MIT licence](LICENSE). The results and texts are derived from that data, so they
are under [CC BY-NC-SA 4.0](results/LICENSE.md).
