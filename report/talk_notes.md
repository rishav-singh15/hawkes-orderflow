# What to say, slide by slide

Ten minutes, twelve slides, so about fifty seconds each. These are notes and not a text to read out. The numbers that may come up in
questions are at the end.

**1. Title.** My name, and one sentence: this is about a model that got better at describing a market and worse at forecasting it.

**2. The job.** A trade is one line: a time, and who was in a hurry, the buyer or the seller. Every five seconds I ask a model who will lead
over the next five. That is all it has to say. I score it only on days that it has not seen. And because prices move in microseconds, I also
ask how long it needs. In the picture you see the main character of this talk. The upper row is fifteen seconds of trades, the lower row
thirty milliseconds of it: a burst. Probably one big order, cut into small pieces.

**3. Part 1 ended with something odd.** In the first part I compared Hawkes models with simple ones. A Hawkes model says that every trade
makes further trades more likely for a while. From left to right you see how long that while is, from less than a millisecond to several
seconds. The upper row says how well the model describes the trades, the lower row how well it forecasts. The best description is a memory
of a few milliseconds. Exactly there the forecast is worth nothing.

**4. Why?** This is the shortest slide and the most important one. The likelihood is an average over trades. A forecast is an average over
time. Thirty trades within ten milliseconds count thirty times in the first. In the second they hardly count, because whoever looks at the
clock at a random moment nearly never lands in those ten milliseconds. The formula says how much a model gains by explaining such pieces.

**5. In fake markets I can see it flip.** On real data I cannot prove that. So I built markets in which I decide who cuts orders into
pieces. From left to right there are more pieces. With few of them the likelihood finds the right memory. At 4.4 percent it falls off a
cliff. My formula, written down before, said 5.6. In real Bitcoin trading a third of all trades are pieces.

**6. Two faults, so two by two.** In the fake markets there were two ways to repair it: train the model on what I really want, or count each
burst once. So two things are wrong, the goal and the form. A neural Hawkes process has a freer form. So I trained four models: the classic
and the neural one, each for both goals. Look at the solid lines. They rise by the same amount for both models: that is the goal. The gap
between them is the form. So the two faults are separate, and about equally large. Now look at the dashed lines, where every burst counts
once. They are nearly flat. So it was the bursts, just as the pencil said.

**7. The usual machine learning models, with a clock running.** Up is a better forecast, right is slower, and each line on the axis is ten
times slower than the one before. At the top are the two networks that keep a memory of their own: the neural Hawkes process, and a GRU.
They are about 30 percent better than my old regression, on every single day. But they need 578 and 226 nanoseconds, and
not 32. And the two green points are about as far left as the old regression, and higher. How I got there is the rest of this talk.

**8. So what do the networks know?** I did not want to stop at "the network is better". I ruled things out. Trees and a small network may
mix my old memories in any way they like, and in August that brought 7 percent on Bitcoin and nothing on Ether. (In the last picture they
stand higher, because there they already see the new way of counting that comes next.) The GRU sees only counts per second and no
microseconds, and it does just as well. So it has to be something about how trades are counted.

**9. The network's answer.** So I asked it. I took a random moment, slipped in a burst of one, two, five, a hundred trades, and looked how
far the forecast moves. The purple line is its answer. The first trades count a lot. After five it has heard enough. On the right I let the
data say directly what a trade is worth when others came just before it. The green line is my formula.

**10. Half of it fits into one line.** One divided by one plus r. The second trade in a burst counts a half, the third a third. Add the
plain difference next to the ratio, and a straight line gets about half of what the network had gained. And it has a meaning: it is the
chance that a Hawkes model would give to "this trade is a new decision, and not an echo of the last ones". So the old model gave me the
shape after all.

**11. As a circuit.** Then I wrote both models as hardware, in Verilog, and sent them through open tools. The better model has no divider,
and so it is smaller and nearly twice as fast. I checked it against my C++ code on 2.4 million real trades, and not one bit is different. It
has not run on a board, and I say so.

**12. What I would not bet on yet.** October and November were open days when I built this. So there is a plan for February, fixed before
February begins, and I will report whatever comes out. And half of what the network knows I still cannot write down.

## Questions that may come

- **Can you make money with it?** I do not know, and I did not test it. There are no fees, no spread and no queue in here.
- **Why not a transformer?** It looks at the whole past for every forecast. I wanted models that carry a small memory from trade to trade,
  because the time per trade is part of the question.
- **Is an R² of 0.13 not tiny?** For the next five seconds of a market it is a clear signal. A constant guess gets zero, and the last five
  seconds alone get 0.08.
- **Why is a CPU faster than your chip?** The chip family is from 2014 and has a clock of 147 MHz. But a chip can sit on the network cable,
  and a CPU gets the trade only after the network card and the operating system.
- **How do you know that the model does not see the future?** I replaced all trades after some moment, and no forecast before that moment
  changed. That is a test in the repo.
- **What was your biggest mistake?** My first fake markets had bursts that were too tame, and there the likelihood did no harm. Only with
  the burst sizes of the real data did I see the cliff.
