# Mei and Eisner 2017, the neural Hawkes process

*The Neural Hawkes Process: A Neurally Self-Modulating Multivariate Point Process*, NeurIPS 2017.
[arXiv 1612.09328](https://arxiv.org/abs/1612.09328)

**Read:** the introduction, the model, the likelihood, the prediction experiments and the appendix on training. Not the proofs.

**What they do.** A Hawkes process gives every event a fixed push that fades. Here an LSTM decides the push. Its memory cells fade
between events, each at its own speed, and an event can raise a rate, lower it, or do nothing, depending on what came before. The model
is trained on the likelihood, with the integral worked out by random sampling.

**What they find.** Better likelihood than a Hawkes process, even with very few hidden units. One of the
datasets is close to mine: buys and sells of a single stock, about 300,000 of them. There the model guesses the *type* of the next event
better than an earlier recurrent model (Du et al. 2016). For its *time*, neither of the two is consistently better.

**Weak spots.** Prediction stops at the next event. Nothing asks what the model expects further ahead, and nothing asks how long a
forecast takes.

**What I take.** The model itself, which is the "neural" row of my 2×2. And a warning: better likelihood, yet no better guess of the time.
