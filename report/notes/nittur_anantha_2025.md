# Nittur Anantha and Jain 2025, the base paper

*Forecasting High Frequency Order Flow Imbalance using Hawkes Processes*, Computational Economics 67, 279–312.
[doi](https://doi.org/10.1007/s10614-025-11039-3) · [free 2024 preprint](https://arxiv.org/abs/2408.03594)

**Read:** the whole 2024 preprint. Not the published version, which may differ.

**Claim.** Among seven models, a Hawkes process with a sum of exponentials gives the best forecast of the next
minute's imbalance between sell trades and buy trades.

**Data.** Nifty futures on India's National Stock Exchange. One contract, one day: 19 September 2018. That gives
315 one-minute forecasts.

**Test.** Refit every minute on the past hour, simulate 500 futures, and see how much probability the simulations
gave to what really happened. The models are then compared with Hansen's test for superior predictive ability.

**Result.** The p-values are 0.743 for the sum of exponentials, 0.257 for a non-parametric Hawkes, 0.101 for a plain
VAR and 0.002 or less for the rest. A low value means "beaten by something else". So the honest reading is that
three models survive, and one of them is a VAR on binned counts.

**Weak spots.** One day is one draw, whatever the p-value says. There is no moving average and no multi-speed
regression among the rivals, so we do not learn whether Hawkes beats something *cheap*. The test says who loses but
not by how much. Speed is given as a reason to prefer exponentials, but no timings are shown.

**What I take.** The target, the VAR as a serious rival, and the sum of exponentials. I count buys minus sells; they
count sells minus buys, so signs are flipped. Many days instead of one, and a gap with an interval instead of a
p-value alone.
