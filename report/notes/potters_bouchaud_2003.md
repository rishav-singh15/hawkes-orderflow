# Potters and Bouchaud 2003, how much a trade moves the price

*More statistical properties of order books and price impact*, Physica A 324, 133–140.
[arXiv cond-mat/0210710](https://arxiv.org/abs/cond-mat/0210710), [doi:10.1016/S0378-4371(02)01896-4](https://doi.org/10.1016/S0378-4371(02)01896-4)

**Read:** the whole preprint, nine pages. For this project the second half matters, on price impact.

**What they do.** They take a trade of volume V and look how far the middle price has moved some time later. Data: Vivendi and Total in February 2002, Barclays
in May and June 2002.

**What they find.** The move grows with the *logarithm* of the volume, and not with a power of it. So a small trade moves the price much more, for its size, than a
large one. The shape hardly changes with the time after the trade. Part of the reason they give: large orders are mostly sent when the other side of the book can
take them.

**Weak spots.** Three stocks and one or two months each. The logarithm is read off a plot, without a formal test against a power law.

**What I take.** It is about the price and I forecast the balance of trades, so it is a cousin and not a proof. But the damped regression has the same shape: a burst of n trades
counts 1 + 1/2 + 1/3 + … + 1/n, and that sum grows like a logarithm too.
