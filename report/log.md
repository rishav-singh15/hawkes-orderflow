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

# Part 2

In Part 1 a Hawkes model with the best likelihood gave a poor forecast, and I repaired it by counting bursts once. That left a question
open: *when does a model that describes the market better forecast it worse, and what does fixing that cost in nanoseconds?* The plan had
seven steps: read, fake markets, a 2×2 of model and goal, machine learning rivals, one more locked test, a real chip design, and a write-up.
Nothing of Part 1 was changed for it.

## 18. Fake markets: when does the likelihood mislead?

A known Hawkes process makes the decisions. Then a share of them is cut into pieces about a millisecond apart, with the burst sizes of the
real data. Ten markets for each of twelve levels, two days each: fit on the first day, forecast the second.

**What I expected.** "With no bursts, likelihood training wins or ties. Past some level of bursts, training on the forecast wins." A formula
written before the run (`why.md`) put the flip at 5.6% pieces.

**Result** (`results/11_fake_markets.json`). R² of the forecast, average of ten markets:

| Trades that are later pieces | 0% | 2.5% | 4.1% | 5.9% | 11% | 25% | 48% |
|---|---|---|---|---|---|---|---|
| Memory that the likelihood picks | 4.2 s | 4.2 s | mixed | 2 ms | 1 ms | 1 ms | 1 ms |
| One memory, picked by likelihood | 0.219 | 0.205 | 0.166 | 0.001 | 0.001 | 0.001 | 0.001 |
| One memory, picked and trained by forecast | 0.218 | 0.205 | 0.198 | 0.190 | 0.170 | 0.132 | 0.097 |
| Five memories, likelihood | 0.219 | 0.204 | 0.197 | 0.188 | 0.165 | 0.120 | 0.086 |
| Five memories, forecast | 0.218 | 0.204 | 0.198 | 0.190 | 0.170 | 0.132 | 0.097 |
| Five memories, likelihood, bursts counted once | 0.218 | 0.212 | 0.209 | 0.205 | 0.196 | 0.173 | 0.147 |
| Someone who knows the true process | 0.219 | 0.213 | 0.210 | 0.207 | 0.197 | 0.174 | 0.148 |

The guess was right, and the flip came at 4.4%, a little earlier than the formula says. In the real data a third (Bitcoin) and half (Ether)
of all trades are pieces.

**What I did not expect.** Changing the goal repairs the wrong memory, but not much more. Cleaning the data repairs nearly everything. So
there are two faults, a wrong goal and a wrong *form*: a Hawkes model gives every piece the same push.

**A detour.** At first I made up burst sizes with a simple formula, and five memories suffered no harm at all. Real bursts have a much
longer tail: one decision in 49 reaches the market in ten pieces or more (`results/11_burst_sizes.json`). Only with the real sizes did the
fake markets behave like the real one.

## 19. August: do the networks know something, and what? (a search, so nothing here counts as a test)

Networks learned from July and forecast August. I looked at August as often as I liked. That is what this month is for.

**Do they know something?** In Part 1 nothing had beaten the regression.

| R² on August | Bitcoin | Ether |
|---|---|---|
| Regression on four fading memories, bursts counted once | 0.116 | 0.057 |
| Small network on all seven memories of Part 1 | 0.125 | 0.056 |
| Boosted trees on the same seven | 0.124 | 0.057 |
| GRU, a network that reads the counts second by second | 0.138 | 0.067 |
| Neural Hawkes process, trained on the forecast | 0.142 | 0.070 |

They do. A gain like that makes me suspicious, so I changed all trades after some moment and looked at the forecasts before it. None of them
moved. That check is now a test (`tests/test_part2.py`).

**What is it not?** It is not a clever mix of the old memories. The small network and the trees may bend and combine all seven in any way,
and gain 7% on Bitcoin and nothing on Ether. It is not in the microseconds either: the GRU only gets the number of buys and sells per
second.

**So it has to be the counting.** I gave a straight line one idea after the other. Each row is a way to count trades, each column is what
the line gets to see of the four memories (`results/12_open_the_box.json`):

| | Bitcoin: ratios | differences | both | Ether: ratios | differences | both |
|---|---|---|---|---|---|---|
| Every trade counts 1 | 0.112 | 0.044 | 0.113 | 0.048 | −0.002 | 0.047 |
| Every burst counts 1 | 0.116 | 0.087 | 0.121 | 0.057 | 0.037 | 0.058 |
| Logarithm of the trades in each second | 0.118 | 0.118 | 0.129 | 0.058 | 0.051 | 0.060 |
| A trade counts 1/(1+r) | 0.117 | 0.126 | **0.132** | 0.059 | 0.059 | **0.063** |

Here r is the number of trades that the same side has just made, fading with a half-life of 0.26 s. So two things help, and they help each
other. *A trade says less when its own side has just traded. And an imbalance says more when more trades stand behind it.* A straight line
with both ideas gets 61% of the way from the regression to the neural Hawkes process on Bitcoin, and 42% on Ether. I call it the **damped
regression**.

**Then I asked the network itself.** At 2,000 random moments I slipped in a burst of n trades on one side, one millisecond apart, and looked
how far the forecast moved:

| Trades in the burst | 1 | 2 | 3 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|---|---|
| Neural Hawkes, Bitcoin | 0.05 | 0.15 | 0.25 | 0.33 | 0.31 | 0.28 | 0.26 | 0.27 |
| Neural Hawkes, Ether | 0.09 | 0.23 | 0.30 | 0.30 | 0.26 | 0.22 | 0.20 | 0.19 |
| Damped regression, Bitcoin | 0.04 | 0.08 | 0.10 | 0.15 | 0.22 | 0.30 | 0.42 | 0.51 |
| Damped regression, Ether | 0.07 | 0.11 | 0.14 | 0.19 | 0.25 | 0.32 | 0.41 | 0.48 |

I had expected a curve that gets flatter and flatter. It does get flatter, but then it *falls*. Three to five trades are the strongest sign.
A hundred say about as much as three on Bitcoin, and less than two on Ether. My formula has the first half of this and not the second.

**Where does 1/(1+r) come from?** I noticed only later that a Hawkes model has an answer. Give it a base rate μ and one short memory. When a
trade comes, the rate is μ + αβr, and the part μ of it does not come from the trades before. So the chance that this trade is a new
decision, and no echo, is μ/(μ + αβr) = 1/(1 + r/r₀). Seismologists separate shocks from aftershocks this way. So a trade counts as much as
it is likely to be new.

Then the likelihood should also know the right r₀. It does not. Fitted on the day before, it chooses 0.36 for Bitcoin and 0.18 for Ether,
and the R² falls to 0.111 and 0.054. With r₀ = 1 it was 0.132 and 0.063. A real Hawkes model with all its memories does not help either. It
is the riddle of Part 1 once more: the likelihood damps too hard, because it is busy with the bursts. The shape is from the Hawkes model,
the number has to come from the forecast.

**Can the formula learn the second half?** I tried. I sorted the trades by r into seven groups and let the straight line say what a trade of
each group is worth. For a memory of four seconds the first few trades of a burst count nearly in full, and then it drops. For a memory of a
minute it drops from the second trade on. 1/(1+r) runs between the two, and the free curves gain only 2 to 3% over it. I also tried formulas
that stay flat for the first trades, and a plain cut-off after a few. On the average of both coins none of them was better. So the formula
stays as it is. About half of what the networks know I can write down. The other half I cannot.

## 20. September chooses the settings (rule fixed, no guess written down)

Six settings for each family, networks learn from July and August, and the rule is the one of Part 1: best average R² of the two coins, then
the cheapest within 1% of it. Not one trade of October or November was used (`results/13_settings.json`).

| | Chosen | Average R² | Bitcoin | Ether |
|---|---|---|---|---|
| Regression of Part 1 | (fixed) | 0.089 | 0.117 | 0.061 |
| Damped regression | four memories, ratios and differences | 0.103 | 0.135 | 0.072 |
| Small network | 16 neurons, damped memories | 0.106 | 0.138 | 0.074 |
| Boosted trees | 600 trees with 16 leaves, damped memories | 0.107 | 0.139 | 0.075 |
| GRU | 32 cells | 0.113 | 0.147 | 0.079 |
| Neural Hawkes process | 32 cells, three passes | 0.116 | 0.151 | 0.081 |

- The order of August has held.
- The small network and the trees could choose between plain and damped memories. Both chose damped, and gain 7% by it.
- The GRU and the neural Hawkes process took the largest size I offered, so a larger one might be better still. I leave it there. With 32
  cells they already need far more time than the regression.

## 21. What I expect from October and November

Written on 25 December at 22:20, before any new model has forecast a day of these two months. I know how the *old* models did there, from
Part 1. What follows rests on July to September.

1. Of the four models in the 2×2, the neural Hawkes process trained on the forecast is the best on both coins. It beats the regression of
   Part 1 by more than 10%.
2. Trained on the likelihood, the same network has a far better likelihood than the classic model. Its own forecast is no better than the
   regression.
3. The classic model gains when it is trained on the forecast, and still ends a little below the regression.
4. Counting bursts once helps both likelihood models. The network trained on the forecast hardly changes, because it has found out about
   bursts by itself.
5. The order of September holds: neural Hawkes, GRU, then trees and small network, then the damped regression, then the regression of Part 1.
6. The damped regression beats the old one by 10 to 15%, which is about half of what the networks gain.
7. (Added at 23:12, still before the run.) One second and thirty seconds ahead the damped regression beats the old one too. It is a better
   way of counting, and not a trick for five seconds.

**A correction, still before the run (23:50).** Point 2 rests on a number from August that I misread. The likelihood network has no formula
for the next five seconds. So I let it play 32 possible futures from every step and take the average. While making this faster I split the
32 into two halves and compared them. They agree less than I had thought: on two September days, only 79% (Ether) and 88% (Bitcoin) of the
forecast's variance is signal. The rest is the noise of too few futures, and I had held it against the network. So the script now also
reports what it would score with endless futures (its R² divided by that share), and the comparison uses this number. I expect point 2 to be
half wrong: the likelihood network beats the regression, and is still clearly behind its twin.

**Result** (run on 26 December, 00:03 to 01:24, `results/14_all_models.json`). R² on 61 days:

| | Trained on | Every trade counts: Bitcoin | Ether | Bursts count once: Bitcoin | Ether |
|---|---|---|---|---|---|
| Classic Hawkes | likelihood | 0.089 | 0.034 | 0.112 | 0.057 |
| | forecast | 0.112 | 0.051 | 0.116 | 0.059 |
| Neural Hawkes | likelihood, without the noise of its simulation | 0.117 | 0.052 | 0.122 | 0.066 |
| | forecast | **0.147** | **0.076** | 0.125 | 0.070 |

| | Bitcoin | Ether |
|---|---|---|
| Regression of Part 1 | 0.113 | 0.057 |
| Damped regression, differences only | 0.124 | 0.061 |
| Damped regression | 0.133 | 0.066 |
| Small network | 0.133 | 0.069 |
| Boosted trees | 0.136 | 0.070 |
| GRU | 0.145 | 0.077 |
| Neural Hawkes process, average of three runs | 0.146 | 0.076 |

My seven points:

1. Right. The neural Hawkes process trained on the forecast wins the 2×2 on both coins. It is 29% and 33% above the regression of Part 1,
   and better on every single day.
2. Wrong, twice. The likelihood network does not have a far better likelihood than the classic model: 0.05 more per trade on Bitcoin, and
   the same on Ether. It learned once a month, and the classic model learns again every night. And the correction of 23:50 went too far:
   without noise it is about level with the regression, a little above on Bitcoin and 9% below on Ether. My first guess was closer.
3. Right.
4. Half wrong. Counting bursts once helps both likelihood models. But the network trained on the forecast does not "hardly change". It
   *loses* 15% on Bitcoin and 8% on Ether. The size of a burst is a message, and merging deletes it.
5. Right, with a tie at the top. The GRU and the neural Hawkes process are within 1% of each other.
6. Nearly right. The damped regression gains 17% and 16%, a little more than I said, on 61 and 60 of the 61 days. That is 60% and 49% of
   what the neural Hawkes process gains.
7. Right, and by more than I thought: 20% and 18% one second ahead, 23% and 29% thirty seconds ahead (`results/14_other_horizons.json`).

**What I did not see coming.** The two faults are separate, and they are equally large. Changing only the *goal* brings 25% (classic) and
26% (neural) on Bitcoin, 49% and 46% on Ether. Changing only the *form* brings 30% and 32% on Bitcoin, 52% and 48% on Ether. And they
multiply: 1.25 times 1.30 is 1.63, and the real step from one corner to the other is 1.65. So it fits into one sentence: *training on the
likelihood costs a fifth of the forecast on Bitcoin and a third on Ether, whatever the model.*

**And it is the bursts.** Only the drawing showed me this (`results/figures/8_two_by_two.png`). When every burst counts once, the goal
hardly matters any more: the forecast goal then brings 3% on Bitcoin, for both forms, and 3% and 6% on Ether. So the likelihood is not a bad
goal as such. It is a goal that bursts can bribe, and the derivation in `why.md` says why.

**Is the network worth its time?** By the rule of Part 1 a slower model has to gain 10%. Against the damped regression the neural Hawkes
process gains 9.8% on Bitcoin and 14.5% on Ether. So it misses my line by a hair on the main market and passes it on the other. I will not
move the line. February will have to say it again.

**The schedule is not the story.** The networks learn once a month and the regression every day. If the regression has to live with the
networks' schedule, it loses 1%.

## 22. How long does each new model take? (guess first, this time)

Written on 26 December at 00:04, before `15_timing.py` has run with the chosen settings. Same busy September day as in Part 1, same machine,
one core, each trade waits for the forecast before it. I have timed single pieces of the engines while writing them, so this is not a blind
guess.

- Regression of Part 1: 30 ns again.
- Damped regression, differences only: 15 to 20 ns. It has one division and no ratios.
- Damped regression with ratios: about 35 ns.
- Small network: 60 to 80 ns.
- GRU and neural Hawkes process, 32 cells each: both around 500 ns. Nearly all of it is one multiplication of a vector with a matrix per
  trade.
- Trees: 2,000 to 5,000 ns. 600 trees, and each one is a walk through memory that the processor cannot foresee.

**Result** (`results/15_timing_Linux_x86_64.json`), in nanoseconds from a trade to its forecast:

| | My guess | Measured |
|---|---|---|
| Regression of Part 1 | 30 | 32 |
| Damped regression, differences only | 15 to 20 | 24 |
| Damped regression | 35 | 42 |
| Small network | 60 to 80 | 127 |
| GRU | 500 | 226 |
| Neural Hawkes process | 500 | 578 |
| Trees | 2,000 to 5,000 | 4,844 |

For the small models I was too optimistic: letting the memories fade costs more than the divisions I had been counting. For the GRU I was
too pessimistic. It has less than half as many multiplications as the neural Hawkes process, needs less than half of its time, and forecasts
just as well. So whoever wants a network for this job should take the GRU.

**These are not my first numbers.** The first run said 266 ns for the small network and 202 for the GRU, which has eight times as many
multiplications. That could not be right, and looking for the reason I found four things:

1. In the first layer of the small network every row waited for the row before it, although the helper that avoids this stood right next to
   it. And four logarithms from the standard library took 50 ns. Repaired, the network takes half the time. Without this I would have called
   it slow, and it was only my code.
2. The GRU's forecasts in C++ were 0.0016 away from those in Python. Both calculate the same. But this GRU remembers for hours, and Python
   had started it ten minutes before midnight and C++ an hour before. With the same start they agree to seven digits. The comparison in
   entry 21 also starts every day with ten minutes of warm-up. On 8 September an hour instead of ten minutes moves the GRU's R² by +0.0003,
   and a whole day by −0.0003 (a side calculation, not in `results/`). I leave the opened test as it is.
3. The networks read 64 bytes at once. When their weights did not begin on a cache line, the same program was 10 to 25% slower, by chance,
   from one run to the next.
4. After a harmless change the neural Hawkes process suddenly took 1,250 ns in the main loop and 600 in the batches right after it. The
   compiler had built a slow copy of the network into the loop. Now there is one copy for all.

The machine is also shared with others. When they are busy, the networks take half as long again, for minutes at a time. So the clock now
runs three times and the fastest run counts, because noise can only add time. The other runs are in the file too.

What I take from this: a number that surprises me is worth an hour, also when it would suit my story. A slow small network would have suited
it well.

## 23. How few bits, and how fast as a circuit? (no guess written down beforehand)

**Bits** (`results/16_fixed_point.json`, September). In Part 1 I cut each number alone and left the others long. Here that would have
failed, because the clock and the fading hang together: with 1,024 clock ticks per half-life, the factor for one tick is so close to 1 that
seven bits round it to exactly 1, and nothing ever fades. So I cut one after the other, the clock first. With 16 ticks per half-life, 7 bits
for the fading are plenty. At the end a memory has 9 bits behind the point, a weight 10, and the table for 1/(1+r) has eight entries. All
cuts together cost 0.6% of the R².

A mistake on the way: the first version lost 3.9%, even with many bits everywhere. I had given r, the number of trades that a side has just
made, only four bits behind the point. It decides how much every trade counts, so it needs its own number of bits. Now it has six.

**The circuits** (`results/17_chip.json`). Both regressions in Verilog, for a Lattice ECP5, with Yosys and nextpnr:

| | Clock cycles | Clock | From a trade to its forecast | Lookup tables | Multipliers |
|---|---|---|---|---|---|
| Regression of Part 1 | 12 | 140 MHz | 86 ns | 2,361 | 15 |
| Damped, differences only | 7 | 147 MHz | 48 ns | 1,260 | 7 |

The dividers make the difference. How many bits of an answer they should find per cycle was a small surprise. Three bits need two cycles
less than two bits, but the clock gets so much slower that the forecast comes later (101 ns).

Two mistakes were found by comparing every output with the C++ engine. With three bits per cycle the answer lost its last bit, because its
register was one bit too narrow. And the first check after synthesis counted one cycle too many. That one was the simulation and not the
circuit: it needed one more pass over the net before the clock moved on.

What this is not: a board. The clock comes from the tool's model of the chip.

## 24. The plan for February, and its rehearsal

Written on 26 December. `PREREGISTRATION_2.md` says what will be tested on February 2027, what I expect, and what each outcome will mean.
Three things I had to decide:

- **Only three comparisons count.** There were seven in entry 21. But every comparison more makes each of them weaker, and these three carry
  the story: is the formula real, is there more in the network that is worth its time, and does the goal decide.
- **28 days can show less than 61.** From the spread of October and November I worked out what February should notice eight times out of
  ten: a gain of about 10% in the first and the third comparison, and 5% in the second. That is enough for all three, if the gains stay as
  they were.
- **January stays with Part 1.** The networks learn from January, so the script refuses to start before the January test of Part 1 has been
  done.

**The rehearsal** (`results/18_rehearsal.json`) runs the whole script on October, a month I know. It gives the numbers that October has in
entry 21 (only the correction for endless futures moves a little, because it is measured on the month itself). And it found a fault: started
in Python's safe mode, the script could not find its neighbour `14_all_models.py`. That would have been a bad surprise in March.

A second fault could not show up here, because this machine has only two cores. With four workers, two of them could have downloaded and
written the same day at the same moment. In a trial with an empty folder that happened 168 times. Now all days are fetched before the
workers start, and how many workers there are depends on the memory of the computer.

October alone would have said: the damped regression is worth it (16% and 14%), the goal decides (24% and 49%), and the network beats the
formula clearly but stays below my line of 10% on both coins (9.5% and 9.5%).
