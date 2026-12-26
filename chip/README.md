# Two models as circuits

Part 1 ended with a hardware function that had never been through a synthesis tool. Here are real numbers, with tools that anybody can
install: Yosys for synthesis and nextpnr for placement and routing.

| | Regression of Part 1 | Damped regression |
|---|---:|---:|
| File | `regression.v` | `damped.v` |
| Clock cycles per trade | 12 | 7 |
| Clock, median of five placements | 140 MHz | 147 MHz |
| **From a trade to its forecast** | **86 ns** | **48 ns** |
| Lookup tables | 2,361 | 1,260 |
| Flip-flops | 1,022 | 498 |
| Multipliers | 15 | 7 |

*Lattice ECP5 (LFE5U-45F), fastest speed grade. In the slowest and most common grade it is 112 and 63 ns. The file `results/17_chip.json`
has every placement.*

The second circuit is the better forecaster as well. It has no divider, and that is most of the difference: a hardware divider works out its
answer bit by bit, like long division on paper. The regression needs three of them side by side, for five cycles.

## Is that faster than a CPU?

No, and it is worth being clear about it. On one CPU core the same two models take 32 and 24 ns (`results/15_timing_*.json`). This chip
family is from 2014 and its clock is about fifteen times slower than the CPU's.

But the two numbers do not measure the same thing. On a CPU the trade first has to come in through the network card and the operating
system, and my timing starts after that. A chip can sit on the network cable. I have no numbers for either way in, so I do not claim a
winner.

## What was checked

1. The Verilog against the whole-number engine in `engine/`, on 200,000 made-up trades.
2. The same on the busiest September day of each coin, 2,387,269 trades.
3. The net of lookup tables, flip-flops and multipliers that comes out of synthesis, on 20,000 made-up trades.

No output differs in any of them. **Not checked:** a real board. The timing comes from the tool's model of the chip.

## What a trade does, step by step

In `damped.v`, one step per clock cycle:

| Cycle | Step |
|---|---|
| 0 | Add the gap to the time left over, count the clock ticks, look up how much each memory fades |
| 1 | Four multiplications: two memories, and the trades that each side has just made (r) |
| 2 | Whole half-lives are a shift |
| 3 | Where is the leading one of 1 + r? At the same time: weights times memories |
| 4 | 1 / (1 + r) is one of eight numbers, and a shift |
| 5 | Add it to both memories. At the same time: the sum of the weights times it |
| 6 | Add up |

The trick is in cycles 3 to 6. The forecast is weight × (memory + new trade), and that is weight × memory + weight × new trade. So the long
multiplication starts before the new trade has been counted, and nothing waits.

How few bits are enough was measured on September (`results/16_fixed_point.json`).

## Limits

- One trade at a time. The next one can start when the last one is done, after 48 ns. The busiest second in the data had 5,408 trades, which
  leaves 185,000 ns for each on average. But trades come in bursts, so a real design needs a queue in front.
- The weights come in from outside. They change once a day.
- An FPGA of a trading firm is newer and faster than this one. Compare the two columns with each other, not with what a firm would get.

## Run it

```bash
pip install -e ".[chip]"                                        # Yosys and nextpnr, 50 MB to download
bash chip/check.sh damped                                       # 200,000 made-up trades, half a minute
bash chip/check.sh regression
python research/experiments/17_chip.py                          # everything in the table, about twenty minutes. Needs two days of trades
```
