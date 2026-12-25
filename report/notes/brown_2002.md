# Brown, Barbieri, Ventura, Kass and Frank 2002, checking the fit

*The Time-Rescaling Theorem and Its Application to Neural Spike Train Data Analysis*, Neural Computation 14(2).
[doi](https://doi.org/10.1162/08997660252741149) · [author's copy](https://www.stat.cmu.edu/~vventura/rescaling.pdf)

**Read:** the author's copy: the theorem, the proof idea and the section on KS and Q-Q plots. The two neuroscience
examples were skimmed.

**Idea.** Stretch time by the model's own intensity. If the model is right, the stretched gaps between events are
independent draws from an exponential with mean 1. So any gap from that distribution is the model's fault.

**The catch with big data.** Their 95% band for the KS plot is 1.36 divided by the square root of the number of
events. One of their two examples has 691 spikes, so the band is 0.05. With 300,000 trades it is 0.0025, and I would
not expect any model of a market to be that good. A rejection then tells you nothing you did not know.

**What I take.** I report how big the KS distance is, not whether a test rejects it. And I do not call a model
"confirmed" because the distance looks small, which is what my old README did with a test that had failed.
