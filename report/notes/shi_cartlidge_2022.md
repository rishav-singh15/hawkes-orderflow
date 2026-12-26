# Shi and Cartlidge 2022, a neural Hawkes process for order books

*State Dependent Parallel Neural Hawkes Process for Limit Order Book Event Stream Prediction and Simulation*, KDD 2022.
[doi](https://doi.org/10.1145/3534678.3539462)

**Read:** the accepted version, except for the appendix.

**What they do.** One continuous-time LSTM per type of event, with the state of the order book as an extra input. Data: five days of three stocks
(Intel, Microsoft, JP Morgan). They predict the type and the time of the next event, and use the model to simulate markets.

**What they find.** Better than a Hawkes process, a plain LSTM and an attention model.

**Weak spots, for my purpose.** Five days are few, the target is the next event, and I found no time per forecast in it.

**What I take.** Neural Hawkes processes on market data are not new. The new part here can only be the question: which goal
to train on, how much of the gain is left five seconds ahead, and how many nanoseconds it costs.
