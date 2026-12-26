# Xia and Tong 2011, fit for what you want to know

*Feature Matching in Time Series Modeling*, Statistical Science 26(1), 21–46.
[doi](https://doi.org/10.1214/10-STS345) · [arXiv 1104.3073](https://arxiv.org/abs/1104.3073)

**Read:** the introduction, the main argument, the part on several steps ahead and the closing remarks. Not the proofs.

**The argument.** The usual way of fitting a time series, maximum likelihood or least squares one step ahead, is the best there is *if the model is
right*. Models are never right. A model that is fitted one step ahead can then miss what you care about, like a cycle that takes
years. So fit it on all steps ahead at once. They test it on simulations and on real series such as measles cases and populations of
blowflies.

**Why it matters here.** This is the general form of my question. A Hawkes model fitted on the likelihood is fitted on the next *event*,
and in my data the next event is often less than a millisecond away. I want the next five seconds.

**What I take.** The prediction for the fake markets: as long as the model is right, the likelihood wins or ties. Once it is wrong
enough, training on the forecast wins.
