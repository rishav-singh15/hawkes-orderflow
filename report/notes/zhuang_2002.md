# Zhuang, Ogata and Vere-Jones 2002, which earthquakes are aftershocks?

*Stochastic Declustering of Space-Time Earthquake Occurrences*, Journal of the American Statistical Association 97(458), 369–380.
[doi](https://doi.org/10.1198/016214502760046925)

**Read:** only the abstract. The paper is behind a paywall.

**The idea.** A catalogue of earthquakes mixes independent shocks with aftershocks. Nobody can say for sure which is which. But a Hawkes model (their ETAS model) can say *how likely* it is: the
base rate at that moment, divided by the whole rate. They use this to split the catalogue in two.

**What I take.** Put trades in place of earthquakes. With one short memory the chance that a trade is new, and no echo of the trades before it, is μ/(μ + αβr) = 1/(1 + r/r₀). That is the shape of my
damped regression, and it gives the formula a meaning: a trade counts as much as it is likely to be a new decision. Experiment 12 lets the likelihood choose r₀ as well. That turned out to be a bad idea, and I find it telling.
