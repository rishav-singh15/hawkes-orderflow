# The second plan: February 2027

Written on 26 December 2026, before any trade of January or February 2027 existed. This file, the settings and the code are frozen by the git tag
`prereg-v2`, and the tag has to be public before 1 February 2027. In March I run the test once and report whatever comes out.

The first plan stays as it is. January 2027 is the second test of the models of Part 1 (`PREREGISTRATION.md`). It says nothing about the new
ones.

**What has been seen so far.** June 1–7, and every day from 1 July to 30 November 2026. The networks and the new formula were explored on
July and August. Settings were chosen on September. The final models have forecast October and November once (log, entry 21), and I know how
they did.

## The question

Part 2 found that a neural Hawkes process beats the regression of Part 1 when it is trained on the forecast, and that about half of what it
knows fits into one formula. Does that hold on days that did not exist when I wrote it down?

## Data, target, score

- Binance spot trades, BTCUSDT (the main test) and ETHUSDT (a repeat on a second market, with the same settings).
- **Test days: 1 to 28 February 2027.**
- Every 5 seconds, forecast (buys − sells) / (buys + sells) over the next 5 seconds. Trades are counted, not summed by size. A step without
  trades counts as 0.
- **Score: out-of-sample R²**, pooled over the days. 0 is what a constant gets, namely the average of the last 7 days.
- A day is left out only if more than 1% of its trade IDs are missing. The script checks this. It does not depend on any score.

## The models, with their exact settings

| Name | Settings | Learns from |
|---|---|---|
| **Regression of Part 1** | Three memories: 0.26 s, 4.2 s, 67 s. Ratios. Bursts under 3 ms merged | the last 7 days, every day anew |
| **Damped regression** | Four memories: 0.52 s, 2.1 s, 8.4 s, 67 s. Ratios and differences. A trade counts 1/(1+r), and r fades with 0.26 s | the last 7 days, every day anew |
| **Neural Hawkes process** | 32 cells, three passes, trained on the forecast. Three training runs, and I average what they lose | 1 December to 31 January, once |
| **The same, trained on the likelihood** | Same size, same training, one run. Its forecast is the average of 32 futures that it plays through. The noise that is left in it is measured and taken out, in its favour | 1 December to 31 January, once |

The settings are in `research/neuralflow/settings.yaml`, `research/neuralflow/contenders.py` and `research/experiments/14_all_models.py`.
Every signal goes through a straight line that is fitted on the last 7 days. Nothing learns from the day it forecasts.

## Three comparisons, and nothing else, count as tests

| | What it answers |
|---|---|
| The damped regression against the regression of Part 1 | Was the lesson from the network real? |
| The neural Hawkes process against the damped regression | Is there more in the box that is worth its time? |
| The neural Hawkes process trained on the forecast against the same one trained on the likelihood | Does the goal decide? |

For each: the difference in R² with a 95% interval from resampling blocks of 5 neighbouring days 10,000 times, and a p-value with the Holm
correction for three comparisons. In the third one, both networks count with one training run.

**"Worth it"** means both: the Holm p-value is below 0.05, and the gain is at least 10% of the rival's R².

**What I will recommend:** the fastest of the first three models, unless a slower one is worth it against it. On the machine used here the
regression of Part 1 takes 32 ns per trade, the damped regression 42 ns and the neural Hawkes process 578 ns.

## What each outcome will mean

| Result on BTC | Conclusion |
|---|---|
| Damped beats the old regression, and it is worth it | A trade says less when its own side has just traded. That is a fact about this market, not about August |
| Damped beats it by less than 10% | The idea is right, but not worth a new model |
| Damped does not beat it | I fitted a formula to the months I had seen. Then Part 2 has shown why the likelihood misleads, and no better model |
| Neural is worth it against damped | There is more in the box than I could write down, and whoever has the time for it should use the network |
| Neural beats damped by less than 10% | The formula is enough |
| Forecast training does not beat likelihood training | My explanation of Part 1 is wrong, or it does not carry over to networks |

**What 28 days can show.** Worked out from the spread of October and November, on Bitcoin: eight times out of ten the test should notice a
true gain of about 10% in the first and in the third comparison, and of 5% in the second. So "no difference" will mean
"smaller than that".

ETH counts as agreeing if each difference has the same sign and the same "worth it" answer.

## My guess

The damped regression beats the old one by 12 to 20% on both coins, and is worth it. The neural Hawkes process beats the damped regression
by 7 to 14%. On Bitcoin it was 9.8% in October and November, so whether it passes my line of 10% is a coin toss. Training on the
forecast beats training on the likelihood by 15 to 35% on Bitcoin and by 30 to 60% on Ether.

## Everything else is exploratory

The classic model with both goals, the runs with merged bursts, the GRU, the trees and the small network, the likelihood per trade. The
script prints them too. I will show them and not call them tests.

## Limits of this plan

- The networks look at January's trades to learn. So the January test of Part 1 has to be done first, and the script insists on it.
- Same two coins, same exchange. February can say whether the result lasts, and not whether it holds elsewhere.
- Another computer will train slightly different networks, because processors round in different ways. That is one reason for averaging
  three runs.
