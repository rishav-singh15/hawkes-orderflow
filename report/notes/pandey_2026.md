# Pandey 2026, the other end of the scale

*TickSSM 3: Nested Multi-Horizon Order-Flow Forecasting with Fused Continuous-Time Scans*.
[arXiv 2612.26164](https://arxiv.org/abs/2612.26164)

**Read:** the main text. I found it while preparing this project and left it closed until the locked test was over, because it covers
October to December 2026.

**Claim.** One neural network with 3.5 million parameters reads raw trades and forecasts volatility, trade counts, returns, order flow
imbalance and jumps, from 5 seconds to 15 minutes ahead.

**On my target.** For the imbalance over the next 5 seconds, on held-out futures data, it reports a rank correlation of 0.254. Boosted
trees get 0.188 and a small regression on four time scales gets 0.197.

**Weak spots.** The rivals for that target do not include a regression on fading memories of the trades, or a Hawkes model. The work per trade
is constant, but I found no time per trade. The paper is nine days old and has not been reviewed, as far as I can see. Some of its
trading results are very large and quoted before costs.

**What I take.** Its numbers cannot be laid next to mine: other markets, other sampling, rank correlation instead of R². But it asks
the obvious next question. How much of what a large network finds could a regression on three memories find as well?
