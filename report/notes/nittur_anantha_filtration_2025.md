# Nittur Anantha, Jain and Maiti 2025, throw things out before you count

*Order-Flow Filtration and Directional Association with Short-Horizon Returns*. [arXiv 2507.22712](https://arxiv.org/abs/2507.22712)

**Read:** the first version, which had another title (*Order Book Filtration and Directional Signal Extraction at High Frequency*): introduction, method, data, results
and discussion.

**What they do.** The imbalance of an order book counts all orders alike, although many are cancelled within milliseconds. They drop orders that live too short, are
changed too often, or are changed too quickly, and count again. Data: three days of Bank Nifty futures.

**What they find.** The filtered imbalance goes along better with the price move. A Hawkes model that is fitted afterwards changes little. When they count only trades, it changes
a lot more.

**Weak spots.** Three days. And they say themselves that they do not forecast: imbalance and price move are measured over nearly the same time.

**What I take.** The same thought from another side: not every event deserves the same weight. They drop orders by a threshold. I let a trade count less, the more of its own side
stand just before it, and test it on a forecast.
