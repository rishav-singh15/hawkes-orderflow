# Marcellino, Stock and Watson 2006: the other side

*A comparison of direct and iterated multistep AR methods for forecasting macroeconomic time series*, Journal of Econometrics 135.
[doi](https://doi.org/10.1016/j.jeconom.2005.07.020)

**Read:** the working paper version: introduction, methods, main results and conclusion.

**What they do.** To forecast a year ahead you can fit a one-month model and roll it forward twelve times (*iterated*), or fit the
year ahead at once (*direct*). In theory the first is more precise and the second is safer when the model is wrong. They try both on 171
monthly series of the US economy.

**What they find.** The iterated forecasts usually win, more so for long horizons and when the model may look far back. The gains are small.

**Why it matters here.** It is a warning against my own idea. "Train on what you want to forecast" sounds obvious, and on real data it often
loses. The difference is the amount of data. They have about 500 months per series. I have 17,280 steps per day, so what direct training
loses in precision hardly shows.

**What I take.** Do not promise that direct training wins. Test it where the truth is known, and find out *when*.
