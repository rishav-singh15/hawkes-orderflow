# Why the best likelihood can give a poor forecast

In Part 1 one thing stayed odd. A Hawkes model with a memory of a few milliseconds had by far the best likelihood, and its forecast of the
next five seconds was worth nothing. This page works out why, with pencil and paper. Experiment 11 then checks it in markets where I know
the truth.

## Where the likelihood comes from

Cut time into tiny pieces of length dt. If the model says that trades come at rate λ(t), then a piece holds a trade with probability λ(t)·dt
and stays empty with probability 1 − λ(t)·dt. Multiply over all pieces and take the logarithm. The empty ones add up to an integral, because
ln(1 − λ·dt) is −λ·dt when dt is tiny:

$$\ln L=\sum_{\text{trades } i}\ln\lambda(t_i)\;-\;\int_0^T\lambda(t)\,dt$$

So a model is paid for a high rate at the moments when trades came, and fined for a high rate at all other moments. (The factors dt are the
same for every model, so they drop out of any comparison.)

In a Hawkes model with fading memories the rate is a base rate plus weights times memories. Each memory is a sum of exponentials, so the
integral has a closed form, and nothing has to be simulated.

## What a burst is worth

Take the simplest rival first: trades come at random, at Λ per second, half of them buys. Its rate is Λ/2 for each side, and it earns
ln(Λ/2) − 1 per trade.

Now let a share q of all trades be *pieces*: later parts of a split order, each about δ after the trade before it. Give the model one memory
that is as short as δ. It learns that every trade is followed by another one with probability q.

- **A piece** comes when the rate is about (q/δ)·e^(−s/δ), where s is the gap. The average logarithm is ln(q/δ) − 1.
- **Any other trade** now has to live with a base rate that is lower by the factor 1 − q. That costs ln(1 − q).
- **The integral** does not change. It always adds up to the number of trades.

Put together, the short memory gains per trade

$$G(q)=q\left[\ln\frac{2q}{\Lambda\delta}-1\right]+(1-q)\ln(1-q)$$

Look at the first logarithm. It holds the ratio of two clocks: the time between trades, 1/Λ, and the time between pieces, δ. With three
trades per second and pieces one millisecond apart that ratio is about 300. This is why the likelihood loves bursts: each piece that is
explained is worth two nats or more, while everything that a memory of four seconds knows about my fake market is worth 0.09 nats per trade,
as long as nobody splits an order.

## When does it flip?

The likelihood has to choose one memory. It takes the short one as soon as G(q) is larger than 0.09. With 3.15 trades per second and δ = 1
ms, as in the fake markets, that happens at **q = 5.6%**.

I wrote this formula before I ran the experiment. In the fake markets the flip came at **4.4%**. The formula had to be a little late: it
leaves out that a piece is also pushed by the pieces before the last one, so the true gain is higher.

In the real data the pieces are about a third of all Bitcoin trades and half of all Ether trades. That is far beyond the point where it
flips.

## Why the next five seconds do not care

A memory of one millisecond is empty almost always. With three trades per second it holds something 0.3% of the time. Whoever asks at a
random moment what comes next gets no answer from it.

That is the whole reason, and it fits into one sentence: **the likelihood is an average over trades, and a forecast is an average over
time.** A burst of thirty pieces counts thirty times in the first and hardly at all in the second.

## Two ways to repair it

1. **Change the goal.** Same model, but choose the weights that forecast best.
2. **Change the data.** Count a burst once, and keep the likelihood.

Before the run I expected the first one to win. It did repair the damage from choosing the wrong memory, all of it. But once many trades are
pieces, even the best weights are not good enough, because a Hawkes model gives each piece the same push, and thirty pieces of one decision
do not cause thirty times as many followers. The second repair fixes that, and it nearly reaches what someone who knows the true process can
do.

So there are two different faults: a wrong *goal* and a wrong *form*. A neural Hawkes process may learn for itself that the second piece of
a burst means less than the first. That is what the 2×2 on the real trades is for: two forms, two goals.

## What the real trades say

Experiment 14 crosses the two forms with the two goals, on October and November. If this page is right, the likelihood should cost something
only because of the bursts. That is what came out. With every trade counted, training on the likelihood costs a fifth of the forecast on
Bitcoin and a third on Ether, for the classic model and for the network alike. With every burst counted once, it costs 3 to 6%.

## What the network answered

The network did find out that the second piece of a burst means less than the first. And about half of what it had learned could be written
down as a weight for each trade, 1/(1+r), where r is the number of trades that the same side has just made (log, entry 19).

This page can explain the shape. Take a Hawkes model with a base rate μ and one short memory. When a trade comes, the rate is μ + αβr. The
part αβr comes from the trades before. The part μ does not. So the chance that this trade is a new decision, and no echo of the last ones,
is

$$\frac{\mu}{\mu+\alpha\beta r}=\frac{1}{1+r/r_0},\qquad r_0=\frac{\mu}{\alpha\beta}$$

So the weight says: *count each trade as much as it is likely to be new.* Seismologists separate shocks from aftershocks in the same way.

The network and the formula repair the *form*. The *goal* still matters, even here. If the likelihood is allowed to choose r₀, it takes a
value well below 1, damps too hard, and the forecast gets worse. It is busy with the bursts, as always.
