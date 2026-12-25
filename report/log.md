# Lab log

One entry per experiment. The guess is written down before the run, the result after it.

This project was built in one stretch on 25 December 2026, working from a written plan.

This repo starts with the finished project. The commit names in this log and in `results/` belong to the working copy, which is not published.
The tag `prereg-v1` in this repo was made later than the one described below, and is for the January 2027 test only.

---

## 1. Can I reproduce the plan's pilot table?

The plan quotes four scores for 1 to 4 June 2026, BTCUSDT (learn on one day, score the next, three scored days).
Before building on them I ran the same thing with the starter code as given.

| Model | Plan | Me |
|---|---|---|
| Last window | 0.059 | 0.059 |
| Moving rate, 1.05 s | 0.075 | 0.074 |
| Multi-speed regression | 0.091 | 0.091 |
| Hawkes, five exponentials | **0.048** | **0.074** |

Three match. The Hawkes one does not, and it is the number the plan leans on when it says that plain Hawkes lost
to a moving average. With the code as written it is a tie. I tried the obvious slips. Feeding the forecast formula
memories that were not multiplied by beta, and also skipping the calibration line, gives 0.049, which is close. But
I cannot tell whether that is what happened, so I only record that I could not get 0.048.

What changes: "Hawkes loses to a moving average" is no longer a starting point. It is an open question again.

## 2. The fit was lying

On trades that are random by construction the branching ratio should be close to zero. One seed out of eight gave
0.33. The optimiser in the starter code (scipy's L-BFGS-B) had reported "converged" after 21 steps while sitting
53 log-likelihood units below the top.

The problem is concave, so there is no excuse for a bad fit. I replaced the optimiser with Newton's method, which
needs about 7 steps, and which checks the thing that actually defines the answer: the slope must be zero. On 384
windows of real data no random nudge of the parameters found a better likelihood. If the fit ever fails it now
raises an error.

On the real pilot days both optimisers agree, so the plan's 0.86 branching ratio for 1 June stands.

## 3. My own mistake with the calibration line

Every model's signal goes through a straight line fitted on past days. I first fitted that line on the signals the
model had really given on those days. That sounds stricter, but it is wrong: each refit changes the scale of the
signal, so the line belongs to a different set of parameters. The one-exponential Hawkes scored -3.7.

Fixed by asking what today's parameters would have said about the past days, and fitting the line on that. It
still uses past data only.

## 4. Is the merging rule right?

One order that eats through several prices shows up as several rows with one timestamp, so rows with the same
microsecond and side are merged. The worry is gluing two different orders together. There is a way to catch some
of those: one order can only push the price one way, and the exchange has already joined its fills at a single
price. So a merged event whose price repeats or turns back must hold two orders.

On six pilot days that is 0.02% to 0.07% of events. The simple rule stays.

## 5. Data report on the open days (guess)

- The branching ratio stays between 0.8 and 0.9 on every BTC day, and unmerged rows push it up by 0.03 to 0.06.
- No missing trade IDs, because none were missing in the pilot week.
- Weekends are clearly quieter.
- Random trades at the real average rate give a ratio near 0 when clean, about 0.5 when split, about 0.3 with
  100 ms stamps.

What would change my mind about using this data: missing IDs, or a clean ratio that is nowhere near zero.

**Result.** Wrong on the first point. The ratio runs from 0.63 to 1.00 on BTC, and only 48 of 99 days are between 0.8
and 0.9. Unmerged rows raise it by 0.03 on average, but on 20 BTC days they lower it. The rest held: no missing IDs in
198 files, weekends at about 60% of weekdays, random trades at 0.04 clean, 0.47 split and 0.23 with 100 ms stamps
(I had guessed 0.5 and 0.3).

One surprise. From 30 August the share of BTC events that must hold two orders goes from under 0.2% to as much as 2%.
I feared the clock had changed in the middle of the study. It had not: the last digit of the stamps is still evenly
spread. These are many separate orders filled at one price in one microsecond, often at a round number. The rule
stays, the details are in `data_report.md`.

## 6. Baselines on the develop days (guess)

- The multi-speed regression B4 wins on both coins, with R² somewhere between 0.08 and 0.12 on BTC.
- The best single half-life for the moving rate is about 1 or 2 seconds.
- The VAR lands between the last window and the moving rate.
- More days of history help B3 and B4 up to about a week. They do nothing for B1 and B2, which have only a line to fit.
- Shuffled targets score 0. Targets that are already known score far higher.

What would change my mind: if the last window alone did as well as B4, memory beyond five seconds would be useless
and the whole project would be about nothing.

**Result**, 16 July to 31 August, R² with 7 days of history:

| | BTC | ETH |
|---|---|---|
| Last window | 0.072 | 0.024 |
| Moving rate, best half-life | 0.094 (4.2 s) | 0.033 (2.1 s) |
| VAR, best number of lags | 0.078 | 0.021 |
| Multi-speed regression | **0.102** | **0.040** |

B4 wins on both, as expected. ETH is much harder to forecast than BTC, which I had not thought about at all. The best
half-life on BTC is longer than I guessed. The VAR is weak, and on ETH it loses to the last window: it fits raw counts,
so the few very busy steps pull the weights around. More history helps only the VAR. I use 7 days for every model,
because the VAR needs it and the others do not care.

Both timing checks pass. Shuffled targets give 0.000 to 0.001. Targets that are already known give 0.44 to 1.00.

I also caught a flaw in my own table: columns with different history lengths were measured against different
constants, so they could not be compared. They now share one.

## 7. Hawkes on the develop days (guess)

- H1 has its best likelihood near 1 ms and is close to useless as a five-second forecast.
- More half-lives give a better likelihood, always.
- The forecast score will not follow the likelihood. I expect the grid that starts at 4 ms ("5 slow") to have a
  clearly worse likelihood than the starter grid and about the same forecast.
- H2 beats the moving rate and loses to B4.
- H3 with short windows does worse than H2, because a few hours are too noisy to pin down ten weights. On the two
  pilot days I looked at, it did.

How I will choose: by forecast R² on the validation days, not by likelihood and not on the develop days.

**Result**, 16 July to 31 August:

| Model | BTC likelihood | BTC R² | ETH likelihood | ETH R² |
|---|---|---|---|---|
| Poisson, constant rates | -0.325 | 0 by definition | -0.570 | 0 by definition |
| H1, half-life chosen by likelihood (4 ms BTC, 2 ms ETH) | 0.708 | 0.002 | 1.619 | 0.001 |
| H1, half-life 4.2 s | 0.158 | **0.094** | 0.189 | 0.031 |
| H2, starter grid | 0.907 | 0.084 | 1.907 | 0.024 |
| H2, seven half-lives | 0.909 | 0.084 | 1.910 | 0.024 |
| H3, last 2 hours | | 0.074 | | 0.019 |
| H3, last 24 hours | | 0.086 | | 0.025 |
| *Moving rate, best half-life* | | *0.094* | | *0.033* |
| *B4 on the starter grid* | | *0.102* | | *0.040* |

(Likelihood is per event, on days the model was not fitted on. Higher is better.)

The likelihood and the forecast do not just disagree, they point in opposite directions. The likelihood wants a memory
of a few milliseconds. The forecast wants one of a few seconds. I got one thing wrong: I said H2 would beat the moving
rate, and it loses to it on both coins. So on 47 days the plan's hunch was right, although I could not reproduce its
pilot number.

The best Hawkes model so far is the simplest one, a single exponential, as long as nobody lets the likelihood choose
its half-life.

## 8. The puzzle: why does the better likelihood give the worse forecast? (guess)

Four causes, one experiment each, on the develop days. The target never changes: it is always the imbalance of the
original events.

1. *The millisecond bursts dominate the fit.* Merge same-side events less than 1 ms apart into one, for all models.
   Guess: H2 gains a little, stays below B4.
2. *The base rate is out of date.* Already answered above: shorter refit windows make it worse, not better.
3. *The wrong thing is being optimised.* Keep the Hawkes memories, but fit the weights straight on the next step's
   counts. Guess: no better than H2, because raw counts have the same trouble as in the VAR.
4. *The ratio is biased.* Use the expected difference divided by the recent volume. Guess: a change of 0.002 at most.

And one more thing that follows from the table: grids with no millisecond memories at all. If the forecast wants
seconds, a grid from 66 ms to 17 s should do better than any grid above. That is a choice of grid, not a fifth cause,
so it goes into the same script as the other grids.

After this I stop looking for fixes.

**Result**, gain in R² over plain H2, with a 95% interval:

| Experiment | BTC | ETH |
|---|---|---|
| 1. Bursts merged | **+0.015** (0.012 to 0.019) | **+0.017** (0.014 to 0.019) |
| 2. Shorter refit window (2 hours) | -0.010 | -0.005 |
| 3. Weights fitted on the counts | +0.007 (0.001 to 0.014) | +0.004 (0.001 to 0.007) |
| 4. Difference over recent volume | -0.010 (-0.015 to -0.005) | -0.002 (-0.006 to +0.001) |

The first cause is the big one, and I had guessed "a little". With bursts merged, H2 goes from 0.084 to 0.099 on BTC and
from 0.024 to 0.041 on ETH. It now beats the moving rate, even a moving rate that also gets merged bursts (0.097 and
0.036). It is still behind B4, which gains as well (0.105 and 0.045).

My extra guess was plainly wrong. Grids without millisecond memories do not help: 0.083 and 0.079 on BTC, against 0.084
for the starter grid. So the trouble is not that the model *has* a fast memory. The trouble is in the data: one burst is
counted as many separate decisions. Take the fast memory away, and the slow ones have to explain the bursts.

## 9. How long is a burst, and does the grid change? (guess)

Two settings of the one fix that worked, still on the develop days. Guess: anything from 0.3 to 3 ms gives the same
score, and much longer gaps hurt because they throw away real trades. Guess for the grid: with bursts merged it
hardly matters, and the starter grid is within 0.002 of the best.

**Result.** Wrong again, and in an interesting way. R² by burst length:

| Merge gap | BTC: B2 · B4 · H2 | ETH: B2 · B4 · H2 |
|---|---|---|
| none | 0.094 · 0.102 · 0.084 | 0.031 · 0.040 · 0.024 |
| 1 ms | 0.097 · 0.105 · 0.099 | 0.036 · 0.045 · 0.041 |
| 3 ms | 0.098 · **0.106** · 0.104 | 0.038 · 0.047 · 0.044 |
| 10 ms | 0.096 · 0.104 · **0.106** | 0.038 · 0.047 · **0.047** |
| 100 ms | 0.083 · 0.093 · 0.084 | 0.037 · 0.046 · 0.044 |

For the regression the length hardly matters. For Hawkes it matters a lot, and at 10 ms it catches up with B4. So whether
Hawkes loses depends on a preparation step that the first table in this log did not even mention. The locked test is
now a real question for me: I do not know who wins.

The merging looks only backwards (was the trade just before this one on the same side, less than 10 ms ago?), so it
gives nothing away about the future.

The model also fits better. On days it had not seen, the time-rescaling distance goes from 0.079 (BTC) and 0.080 (ETH) for the starter
grid on all trades to 0.037 and 0.050 for the final four memories on merged ones. Part of that comes cheap, because the hardest gaps are
no longer in the data. And it is still a rejection by any test: with this many trades, 0.003 would be one.
[Figure](../results/figures/6_fit_check.png)

A warning to myself: on the three scored pilot days the same merging makes Hawkes a little *worse* (0.069 against 0.074). Had I
tried the idea there and nowhere else, I would have thrown it away.

## 10. Which memories matter? (a look, not a guess)

This one was cheap, so I looked before guessing, and I say so. On the develop days, with bursts under 10 ms merged, I
gave the regression B4 different sets of half-lives:

| Half-lives | BTC | ETH |
|---|---|---|
| Starter grid, 0.26 ms to 17 s | 0.104 | 0.047 |
| Five, from 1 ms to 67 s | 0.110 | 0.050 |
| Four, from 16 ms to 67 s | 0.110 | 0.050 |
| Two, 4 s and 67 s | 0.107 | 0.046 |
| All twenty, 0.26 ms to 134 s | 0.111 | 0.051 |

What was missing is a memory of about a minute. Five speeds that reach 67 s cost exactly as much as the starter grid
and get nearly everything that twenty speeds get. I add the second and third row to the grids for both Hawkes and the
regression.

## 11. The validation days choose (rule and guess, written before opening September)

The rule. Every family (last window, moving rate, VAR, regression, Hawkes) is tried with four burst lengths (none, 3, 10,
30 ms) and with every rung of the ladder, half-life or number of lags. For each family I take the best average R² over
the two coins, and then the cheapest setting that is within 1% of it. One setting serves both coins. Nothing is tuned
for one coin alone.

A rehearsal of the same script on the develop days gave this (average R² of both coins, best burst length for each):

| | Best | With |
|---|---|---|
| Last window | 0.048 | all trades |
| Moving rate | 0.068 | bursts under 10 ms merged |
| VAR | 0.070 | 10 ms |
| Regression, B4 | 0.081 | 3 ms |
| Hawkes, one half-life | 0.070 | 3 ms |
| Hawkes, several | 0.079 | 10 ms |
| Hawkes, refitted hourly | 0.080 | 10 ms |

Two things I take from the rehearsal. The ladder flattens early: for both families the third memory brings the last
gain worth having. And with its own best burst length, Hawkes is within 2% of the regression.

Guess for September: the same picture. The regression a hair above Hawkes, both clearly above the VAR and the moving
rate, three or four memories chosen for each.

What would worry me: a different order in September. It would mean that the ranking depends on the month, and that 61
test days may not settle anything.

**Result.** The same picture, and the rule picked exactly what the rehearsal had picked: the VAR with 32 lags, the regression with
three memories and a 3 ms burst gap, Hawkes with four memories and 10 ms. Average R² on September: 0.079, 0.089 and 0.088.
The order did not change with the month.

## 12. How long does each one take? (no guess, I should have made one)

One busy September day, every trade in order, each trade waiting for the forecast before it. Cloud machine, one core.

Last window 18 ns, moving rate 26, regression with three memories 30, Hawkes with four 37, VAR 59 if it has to answer after every
trade.

What surprised me is how flat this is. Going from one memory to seven costs about 17 ns, because the processor works on the
memories side by side. The chain that cannot be split is the same for all of them: look up the decay, fade, add, divide.
So on a CPU the honest answer to "how much complexity is worth its latency" is that the latency is hardly the problem.

## 13. The locked days (guess)

Written in `PREREGISTRATION.md`, so that the guess is frozen with the rest: Hawkes 5 to 15% ahead of the VAR, 0 to 4% behind the
regression at its best, and a tie on the same memories.

**Result.** Run once, on 25 December, from the tag `prereg-v1`. 61 days, none left out.

| Hawkes (H2:4) against | BTC | ETH |
|---|---|---|
| VAR, the best simple baseline | **+0.010, +9.9%** (0.007 to 0.013) | **+0.012, +27%** (0.010 to 0.014) |
| Regression at its best | -0.001, -1.3% (-0.004 to +0.001) | +0.000, +0.2% (-0.001 to +0.001) |
| Regression on the same memories | -0.001, -0.5% (-0.003 to +0.001) | -0.001, -1.5% (-0.002 to -0.000) |

Checking the guess: right on BTC in all three. On ETH the lead over the VAR is twice what I had guessed.

Checking the rules, to the letter:

- On BTC the lead over the VAR is 9.9% and the bar was 10%. So by my own rule it is *not* worth it. I am not going to move the bar by a
  tenth of a percent after seeing the number. It changes nothing in practice, because the regression is as good and faster.
- I wrote that ETH agrees if every difference has the same sign and the same "worth it" answer. By that rule it agrees on only one of
  the three. That rule was badly made: a tie can have either sign, and 9.9% and 27% fall on two sides of a line. In words the
  two coins say the same thing. Hawkes clearly beats the VAR and cannot be told apart from the regression.
- The last ETH number is the closest call. The plain interval just misses zero, the Holm p-value is 0.056. It leans towards the
  regression, not towards Hawkes.

**Recommendation by the rule: the regression with three memories.**

One blemish. The result file says commit `ec0472d+edits`. While the test ran I was already editing two other scripts (03 and 09).
The files that the test uses were unchanged, the script checks that itself, and a rerun from the final commit is stored in
`07_final_test_again.json`.

## 14. How few bits? (no guess written down beforehand, so none counts)

I had 12 to 16 fraction bits for a memory in mind, because the slow ones fade by tiny amounts. But I did not write that down before
the run.

**Result.** About half of that. The regression needs 6 fraction bits for a memory, 6 for a weight, 6 for the decay, 8 for a division, and a clock
that ticks four times per half-life. All cuts together cost 0.2% of R² on September and 0.04% on the locked days. Hawkes needs wider
weights (10) and decays (8), and loses 0.2% and 0.4%. The slow memories are no problem, because each one waits until enough time has added
up before it fades.

First I gave each cut the full 1% budget and the sum came out at 1.5% for Hawkes. The five cuts now share the budget.

## 15. What others have found

Searching again before writing, I found two papers on Paris stocks (notes: `muni_toke_2019.md`) in which a regression-like model on Hawkes
memories already matched a Hawkes model at guessing the side of the next trade. So the main finding here is not new in spirit. What this
project adds is another target, stronger cheap rivals, 61 locked days, and the time per forecast next to the score.

## 16. Does the hardware function give the same answers?

I ran it on 200,000 made-up trades and on the busiest September day of each coin, 2,387,269 trades in all. No output differs from the
reference engine (`results/10_hardware_check.json`). So the arithmetic is right. It says nothing about speed or size, because nothing
was synthesised.

Two things broke on the way, both on compilers I had not tried first. Clang rejected a conversion that GCC had let pass. And AMD's headers
do not compile with the C++ library that a Mac uses, because they declare a part of it by hand. That part is about complex numbers, which
nothing here needs, so the script now skips those headers. There was no Mac at hand. I found this by compiling for one from Linux, and by running the
tests on Linux with the Mac's library.

## 17. Everything again, from nothing

At the end I deleted all fits and ran `scripts/run_all.sh` with the final code: every script in order, the locked test included. With the trades
already downloaded it took an hour and a half on two cores.

All scores came out the same, those of the locked test down to the last digit. Two things moved. The puzzle table changed in the fifth
decimal, because I had fixed the rule for gaps of exactly the burst length after its first run. And the timings were a little lower: 29 ns
for the regression, 35 for Hawkes, 58 for the VAR. I keep the first set in the report, because the plan quotes it and the order is the
same. The second set is in `results/06_timing_Linux_x86_64_again.json`.

While comparing this log with the files I found five numbers that I had rounded wrongly in the third decimal, and corrected them. For the
README and the paper a test does that now (`tests/test_numbers.py`).
