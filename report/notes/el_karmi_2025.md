# El Karmi 2025, practice in critical reading

*A Deterministic Limit Order Book Simulator with Hawkes-Driven Order Flow*.
[arXiv 2510.08085](https://arxiv.org/abs/2510.08085)

**Read:** in full. (My plan listed this paper under another author's name. The author is Sohaib El Karmi.)

**Claim.** An order-book simulator driven by Hawkes processes, calibrated on Binance BTCUSDT and one hour of Apple
order-book data, with a branching ratio near 0.8 to 0.95.

**What does not add up.**

- For the same power-law model on BTCUSDT, Table 2 gives a branching ratio of 0.95 and a base rate of 0.12. Table 3
  gives 0.81 and 3.98.
- The data section says about 5 trades per second on average. The fitted model says about 20.
- Table 2 shows the power-law model for BTCUSDT; Table 4 says the exponential one is better.
- The abstract says trades. The data section says perpetual futures, summed over 100 ms windows. In my simulations
  that kind of window alone turns a true branching ratio of 0 into 0.2 or more.

**What I take.** A reminder to write every number to a file once and copy it from there. And one more reason to use
spot data with microsecond stamps.
