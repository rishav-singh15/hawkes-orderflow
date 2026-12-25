# Filimonov and Sornette 2015, how to fool yourself

*Apparent criticality and calibration issues in the Hawkes self-excited point process model*, Quantitative Finance
15(8). [doi](https://doi.org/10.1080/14697688.2015.1032544) · [arXiv](https://arxiv.org/abs/1308.6756)

**Read:** the arXiv version: abstract, the section on time stamps and bundling (4.2), and the conclusion. Not the
sections on power-law kernels.

**Claim.** The branching ratio is biased upwards by several ordinary things: outliers, edges, changes in the base
rate during the day, and exchange messages that arrive in bundles with one time stamp. A mix of plain Poisson
periods with different rates can look almost critical, close to 1, when the true value is 0.

**Why it matters here.** My data has two of those problems by nature. Orders are split into rows, and activity swings
through the day. I test the first by simulation with my own event rate. The second is one reason for H3, the model
that is refitted every hour.

**Weak spot.** It is partly an argument with another group about the S&P futures, so read the strong words in that
light. The simulations stand on their own.

**What I take.** Never read a branching ratio as "how much of the market is self-driven" without saying what else
could have produced it.
