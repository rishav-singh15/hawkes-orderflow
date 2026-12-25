# Decisions, and the reason for each

Short on purpose. Each one says what I chose, why, and what it costs or what would change my mind.

## The question and the target

**Forecast the next 5 seconds of buys against sells, not the price.** Price needs costs, queues and fills before it
means anything, and none of those are in this data. Order flow can be scored honestly with trades alone.
*Cost:* a good score says nothing about profit.

**Count trades, not volume.** Hawkes is a model of *when* things happen, and one giant order would drown everything in a
volume target. *Cost:* a 10 BTC order counts the same as a tiny one.

**A step with no trades has a target of 0.** Leaving those steps out would use the future: at forecast time nobody knows
that nothing will trade.

**Steps do not overlap.** Overlapping windows share trades, so errors would look more independent than they are.

## The data

**Binance spot, not futures.** The futures files are summed over 100 ms windows. Random trades treated like that show a
branching ratio of about 0.2 when the truth is 0. *Cost:* futures are the bigger market.

**Rows with the same microsecond and side are one trade.** They are one order eating through several prices. Left alone they
turn a true ratio of 0 into about 0.5. *Cost:* now and then two orders are glued together, 0.1% of trades on a normal day
and 2% on the worst one.

**Bursts count once.** Same-side trades that follow each other within a few milliseconds are treated as one decision. This
was not in the plan as a main ingredient. It came out of asking why Hawkes had the best likelihood and a poor forecast,
and it turned out to matter more than the choice of model. *Cost:* real, separate trades are thrown together.

**The memory runs on over midnight.** Crypto has no closing time, and restarting the memory was the worst bug in the
college version.

## The models

**Baselines first.** The college project reported 68.5% without noticing that a constant guess scored 64.4%.

**B4, the multi-speed regression, reads the same memories as Hawkes.** Without it, a win for Hawkes could just mean that
several speeds are better than one.

**The half-lives are fixed, not fitted.** Then the log-likelihood is concave and has one best answer. *Cost:* the
half-lives have to be chosen on the validation days instead.

**Newton's method for the fit.** The library optimiser sometimes stopped far from the top and said it had converged.
Newton takes about seven steps, and the loop itself checks that the slope is zero.

**Half-lives are powers of two in microseconds.** Then fading a memory is a bit shift and a table lookup, which makes
the chip version simple. *Cost:* next to nothing, because around the best half-life the score hardly changes from one power of two to the
next.

**The ladder goes up in steps of 16, from 67 seconds down to 1 millisecond.** On the develop days five speeds like that
did almost as well as all twenty between 0.26 ms and 134 s. Hawkes and the regression climb the same ladder.

**An imbalance is never divided by less than one trade.** A memory that has faded to a thousandth of a trade should not
shout "+1". It also keeps the division safe in whole numbers. On the pilot days it changed no score.

**Everything learns from the last 7 days; Hawkes parameters come from the last day.** The VAR needs about a week, the others
do not care, and one day already gives Hawkes hundreds of thousands of trades. *What would change my mind:* a market with
a strong weekly pattern.

**No neural network.** The plan listed it as optional, after everything else. Mehrtens and others found that most of the
reported gain of neural event models came from comparing them with weak Hawkes models. The question here is about the
cheap end, and a network costs microseconds.

## The judging

**The same straight line for every model, fitted on past days.** Without it, a model with the right direction and the wrong
scale would look bad. The line is refitted with today's parameters, because a line belongs to one set of parameters.

**One set of settings for both coins, picked by a rule.** Best average score on the validation days, then the cheapest
setting within 1% of it. A rule cannot fall in love with a model.

**The test days are opened once, after a git tag.** The script refuses to run if the tag is missing or the code has changed.
*Honest limit:* that first tag is not in this repo, which starts after the test. It was made on one computer, minutes before the test. Only a tag pushed to a public server first
would prove the order to a stranger.

**Three comparisons, and the third one is the interesting one.** Hawkes against the best simple baseline says whether it is any good.
Hawkes against the regression says what to use. Hawkes against the regression on *exactly the same memories* says whether the
point process adds anything of its own, because everything else is equal there.

**The interval comes from resampling blocks of 5 days.** Neighbouring days resemble each other, and single days would make
the interval too narrow.

**"Worth it" means a clear gain of at least 10%.** With enough days a gain of 1% becomes significant, and nobody should pay
for it with complexity. The 10% is a judgement, fixed before the test.

**The main chart shows the gap to the winner, not the level.** Good and bad days lift and sink all models together, so intervals of the
levels overlap even where one model is ahead almost every day. The axis is linear, not logarithmic as planned: the slowest model
takes only three times as long as the fastest.

## Speed and hardware

**I time the wait, not the throughput.** In a plain loop the CPU works on several trades at once, and the time per trade
looks better than the time from a trade to its forecast. So each trade in the timing loop has to wait for the forecast
before it.

**No `exp()` in the engine.** Three small tables give the same result to 15 digits and fit in the fastest cache.

**On the chip, each memory keeps its own coarse clock and carries over the leftover time.** The plan used two tables of 4096
numbers, because with one small table short gaps round to "no time has passed" and slow memories never fade. Carrying
the leftover solves the same problem with one table of four numbers and half the multipliers.

**The hardware function is the regression, not Hawkes.** The plan had Hawkes in mind. But the locked days recommended the
regression, and there is no point in building the model that the test advises against.

**All cuts in precision together may cost 1% of R², not each one.** With 1% for each of five cuts, the sum came out at 1.5% for
Hawkes.

**No claim about a real chip.** Vitis HLS does not run here, so nothing was synthesised. The hardware function was
compiled with AMD's own integer types and matches the reference bit for bit. That is a check of the arithmetic, not of
timing or size.

## Where this left the plan

| The plan said | What I did | Why |
|---|---|---|
| Fit with a library optimiser | Newton's method, with a check of the slope | The library stopped 53 log-likelihood units short and called it converged |
| Hawkes scores 0.048 on the pilot days | I get 0.074 and say so | Same code, same days. I could not find the reason |
| Four causes to try for the likelihood puzzle | The same four, plus the length of a burst | Bursts were the cause that mattered, so their length became a setting |
| Two decay tables of 4,096 numbers | One table of four, and each memory keeps its leftover time | Half the multipliers, and it costs next to nothing |
| A paper by "Jain 2025" on a simulator | Cited as El Karmi 2025 | That is who wrote it |
| Two comparisons against rivals | A third one on equal memories | It separates the structure from the memory |

## Publishing

**Two licences.** The code is MIT. Everything computed from the trades is CC BY-NC-SA 4.0, because Binance's terms ask for
that.

**No trades and no signals in the repo.** Only daily totals. Passing on the data is not allowed.
