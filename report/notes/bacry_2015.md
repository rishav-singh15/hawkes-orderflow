# Bacry, Mastromatteo and Muzy 2015, the survey

*Hawkes Processes in Finance*, Market Microstructure and Liquidity 1(1).
[doi](https://doi.org/10.1142/S2382626615500057) · [arXiv](https://arxiv.org/abs/1502.04592)

**Read:** the arXiv version: definitions and stability (2.1), the part on endogeneity (3.2), and the appendix on
estimation. The chapters on price, impact and execution models were only skimmed by title.

**What it is.** A map of the field up to 2015, not an experiment.

**What I take.**

- The process settles down if the matrix of kernel sizes has spectral radius below 1. In one dimension that number is
  also the share of events that were caused by earlier events. This is the branching ratio.
- With exponential kernels the current state sums up the whole past, so the cost of the likelihood grows with the
  number of events and not with its square. Several exponentials keep that property, one extra state each.
- When the decay rates are fixed in advance, the log-likelihood is concave. The authors note that most
  high-dimensional work does exactly this. I do it for the same reason: one best answer.

**Weak spot for my purpose.** The survey is about describing markets. Forecasting out of sample, and what it costs,
is hardly the subject.
