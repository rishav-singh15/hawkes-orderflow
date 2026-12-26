# Stockman, Lawson and Werner 2026: in earthquakes the old model holds

*EarthquakeNPP: A Benchmark for Earthquake Forecasting with Neural Point Processes*, Transactions on Machine Learning Research.
[arXiv 2410.08226](https://arxiv.org/abs/2410.08226)

**Read:** the introduction, the setup, the main results and the discussion.

**What they do.** ETAS, the Hawkes model of seismology, against five neural point processes, on Californian earthquakes from 1971 to 2021. They first
found that the dataset used by earlier papers leaked the future into training and had left out the biggest sequence.

**What they find.** None of the five beats ETAS.

**Why it matters here.** It shows how such a comparison goes wrong, and how it goes right: clean the data first, keep the old model as a
real rival, and score by what the field needs and not only by likelihood.

**What I take.** I was ready for the same answer here. A paper in which the neural model loses is a paper too.
