# Bosser and Ben Taieb 2023, neural point processes put to the test

*On the Predictive Accuracy of Neural Temporal Point Process Models for Continuous-time Event Data*, Transactions on Machine Learning
Research. [arXiv 2306.17066](https://arxiv.org/abs/2306.17066)

**Read:** the introduction, the setup, the discussion of the results and parts of the tables. Not every appendix.

**What they do.** Many neural point processes, the same data and the same tuning for all, and simple models among them.

**What they find.** Two things that matter here. In many datasets most events come in packs within a very short time, and what decides the
likelihood is whether a model can change its rate fast enough between two of them. And for the *type* of the next event, a plain
Hawkes decoder beats the neural ones.

**Weak spots, for my purpose.** Only the next event is predicted.

**What I take.** Their packs are my bursts. I give my network fast cells from the start, so that it has a fair chance on the likelihood.
And I expect a good likelihood to come from the packs and not from anything that helps five seconds later.
