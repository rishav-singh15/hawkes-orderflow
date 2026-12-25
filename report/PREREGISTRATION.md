# The plan for the locked days

Written on 25 December 2026, before any trade from October or November 2026 was downloaded. This file, the settings and
the code are frozen by the git tag `prereg-v1`. After that I run the test once and report whatever comes out.

**What has been seen so far.** June 1–7, July, August and September 2026. The settings were picked on September by a rule that
was fixed before September was opened (log, entry 11).

## The question

Does a Hawkes model forecast the next five seconds of buys against sells better than simpler methods that cost the same
or less?

## Data, target, score

- Binance spot trades, BTCUSDT (the main test) and ETHUSDT (a repeat on a second market, with the same settings).
- **Test days: 1 October to 30 November 2026, 61 days.**
- Every 5 seconds, forecast (buys − sells) / (buys + sells) over the next 5 seconds. Trades are counted, not summed by size.
  A step without trades counts as 0.
- **Score: out-of-sample R²**, pooled over the days. 0 is what a constant gets, namely the average of the last 7 days.
- A day is left out only if more than 1% of its trade IDs are missing. This is checked by the script and does not depend on any
  score.

## The models, with their exact settings (`config/final.yaml`)

| Name | Settings |
|---|---|
| **Hawkes, H2:4** | Four half-lives: 16 ms, 0.26 s, 4.2 s, 67 s. Bursts under 10 ms merged |
| **Best simple baseline, B3:32** | VAR on the last 32 steps. Bursts under 10 ms merged |
| **Regression at its best, B4:3** | Three half-lives: 0.26 s, 4.2 s, 67 s. Bursts under 3 ms merged |
| **Regression on the same memories, B4\*:4** | The four half-lives and the 10 ms of the Hawkes model |

Hawkes parameters are fitted on the day before and used unchanged for a whole day. The regression, the VAR and the straight
line that every signal goes through learn from the last 7 days. Nothing learns from the day it forecasts.

## Three comparisons, and nothing else, count as tests

| Hawkes against | What it answers |
|---|---|
| the best simple baseline | Is Hawkes worth more than a simple method? |
| the regression at its best | Should I use Hawkes or the regression? |
| the regression on the same memories | Does the Hawkes *structure* add anything, or is it just the memory? |

For each: the difference in R² with a 95% interval from resampling blocks of 5 neighbouring days 10,000 times, and a p-value with
the Holm correction for three comparisons.

**"Worth it"** means both: the Holm p-value is below 0.05, and the gain is at least 10% of the rival's R².

**What I will recommend:** the fastest of the three contenders, unless a slower one is worth it against it. On the machine used here
the regression takes 30 ns per trade, Hawkes 37 ns and the VAR 59 ns.

## What each outcome will mean

| Result on BTC | Conclusion |
|---|---|
| Hawkes beats the regression on the same memories | The Hawkes structure adds something of its own |
| Hawkes beats the simple baseline but not the regression | Several memories are what matters, and a plain regression reads them just as well |
| Hawkes does not beat the simple baseline | A good model of *when* trades happen is not a good forecast of *which way* they lean |
| The intervals include zero | I say how small a gain I could have seen, and recommend the faster model |

With 61 days the test should notice a true gain of about 2 to 3% of the rival's R², 8 times out of 10. So "no difference" will mean
"smaller than that", not "I could not tell".

ETH counts as agreeing if each difference has the same sign and the same "worth it" answer.

## My guess

Hawkes beats the VAR by 5 to 15%. It loses to the regression at its best by 0 to 4%. On the same memories it is a tie. That is what
September showed, and I have no reason to expect another order.

## Everything else is exploratory

The whole ladder of models, forecasts 1 and 30 seconds ahead, the hit rate on direction, the likelihood per trade, and the hourly
refit. I will show them and not call them tests.

## Limits of this plan

- The tag was made on the same computer as the test, a few minutes earlier. That keeps me honest, but it proves nothing to a
  stranger.
- So there is a second test on days that do not exist yet: **1 to 31 January 2027**, same code, same settings, same three
  comparisons (`python research/experiments/07_final_test.py fresh`). If this repo is public before 1 January 2027, nobody has to
  take my word for it.
