# Hedges 2026, accuracy against compute

*The Inference-Compute Frontier for Limit Order Book Prediction*. [arXiv 2606.25986](https://arxiv.org/abs/2606.25986)

**Read:** version 2, in full.

**Claim.** On one order-book benchmark, the best loss you can reach falls along a power law as you spend more
operations per forecast. The curve fitted on small models predicts the big ones fairly well.

**Data.** FI-2010: ten days, five Finnish stocks. Trees, boosting, random convolutions and MLP mixers.

**The part that matters to me.** Counting operations is not the same as measuring time. In that study a boosting
model with 528 counted operations took 4.34 ms, and another with 12,276 took 0.28 ms. The neat curve in operations
gets much weaker when the axis is time.

**Weak spots.** The benchmark is old and small, and within a single horizon the fit is often poor. The author says so.

**What I take.** Put measured time on the axis, not a count of multiplications. The times quoted there are hundreds
of microseconds and up; mine are tens of nanoseconds, so this is the far cheap corner of the same picture. And I
compare on many days of raw trades instead of a prepared benchmark.
