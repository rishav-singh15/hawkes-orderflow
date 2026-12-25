# Muni Toke and Yoshida 2019, and Sfendourakis and Muni Toke 2020: this result has a relative

*Analyzing order flows in limit order books with ratios of Cox-type intensities*, Quantitative Finance.
[doi](https://doi.org/10.1080/14697688.2019.1637927) · [arXiv](https://arxiv.org/abs/1805.06682)

*LOB modeling using Hawkes processes with a state-dependent factor*, Market Microstructure and Liquidity.
[doi](https://doi.org/10.1142/s2382626620500148) · [arXiv](https://arxiv.org/abs/2107.12872)

**Read:** in the arXiv versions, the parts on data and on out-of-sample prediction, and the conclusions. Not the proofs.

**What they do.** 36 stocks in Paris, 2015. Guess whether the next trade is a buy or a sell, with parameters from the day before.
Besides a normal Hawkes model they try a *ratio model*: feed the fading memories of a Hawkes process into something close to
a logistic regression.

**What they find.** In the first paper the ratio model on those memories does almost exactly as well as the Hawkes model, and a
simpler Hawkes model beats the full one. In the second, "same side as the last trade" is a hard rival: plain Hawkes loses to it on
more than 90% of stock-days. What helps is information from the order book.

**Why it matters here.** I found these only when searching again before writing the report. They are the closest thing to my main
result: the memories carry the information, and the point-process machinery adds little. What is different here: the target is the
balance of the next five seconds and not the next trade, the rivals include several speeds, and the cost of each forecast is
measured.
