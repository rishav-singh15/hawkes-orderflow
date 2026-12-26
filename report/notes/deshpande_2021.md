# Deshpande and others 2021, far ahead

*Long Horizon Forecasting With Temporal Point Processes*, WSDM 2021.
[doi](https://doi.org/10.1145/3437963.3441740) · [arXiv 2101.02815](https://arxiv.org/abs/2101.02815)

**Read:** the introduction, the model and the experiments.

**What they say.** Neural point processes are trained on the next event. To look far ahead they have to be played forward event by event,
and the errors pile up, because in training the model only ever saw true events, never its own. Their fix is to add a second model that is trained on
*counts* in time bins, and to combine the two.

**What they find.** Much better long forecasts on several real datasets.

**Weak spots.** The new model has a new form *and* a new goal at the same time, so one cannot tell which of the two helped.

**What I take.** That is exactly why I run a 2×2. Two models, two goals, all four combinations. Then the effect of the goal and the effect of the model
can be read off separately.
