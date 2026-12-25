# Mehrtens, Buettner and Stegle 2026, before you reach for a neural network

*Flexible Intensities Matter: A Comprehensive Re-evaluation of Hawkes Processes and Neural Temporal Point
Processes*. [arXiv 2611.06348](https://arxiv.org/abs/2611.06348)

**Read:** the main text up to and including the results on the five standard benchmarks. The medical results and the
long appendix were not read closely.

**Claim.** Neural event models were reported to beat Hawkes by a lot, but the Hawkes models in those comparisons
were tied down to a constant base rate and one exponential. Give Hawkes a flexible base rate and flexible kernels,
and most of the gap goes away.

**Data and test.** Taxi, Stack Overflow, Retweet, Amazon and Taobao, plus two medical data sets. The score is the
log-likelihood per event on held-out sequences.

**Weak spot for my purpose.** No market data, and everything is chosen and scored by likelihood. My project asks
whether a better likelihood even means a better forecast a few seconds ahead.

**What I take.** The order of work: give the simple family a fair chance first. That is why there are several
half-lives and an hourly refit here, and no neural network.
