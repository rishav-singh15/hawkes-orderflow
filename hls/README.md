# How ready is this for a chip?

**In one line: the arithmetic is ready, the timing is unknown.** Nothing here was synthesised, and nothing ran on a board.

**Since then** the same regression has been written in Verilog and gone through synthesis, placement and routing with open tools: 86 ns on a small Lattice chip. That is in
[chip/](../chip/README.md). The rest of this page is as Part 1 left it.

`forecast.cpp` is the recommended model, the regression with three memories, as one hardware function. A trade goes in (microseconds since
the last one, buy or sell), a forecast comes out.

| Step | Done? | What it shows |
|---|---|---|
| How few bits are enough | Yes | All cuts together cost 0.2% of R² in September and 0.04% on the locked days |
| C simulation | Yes, with AMD's open-source integer types and a normal compiler, not inside Vitis | Every output identical to the reference engine: 200,000 made-up trades and 2.4 million real ones |
| Synthesis | **No.** Vitis HLS does not run on the machine used, and there is no Mac version | Latency and size are unknown |
| Co-simulation | No | |
| Place and route | No | Whether it meets timing is unknown |

## What the function does for each trade

For each of the three memories (0.26 s, 4.2 s and 67 s):

1. add the new microseconds to the leftover ones, and see how many clock ticks they make. A tick is a quarter of a half-life
2. fade the two counts, buys and sells: two multiplications of 26 by 7 bits, with a factor from a table of four numbers, and a shift
3. add the trade
4. divide (buys − sells) by (buys + sells), to 8 fraction bits
5. multiply by a 10-bit weight and add it up

The division is probably the slowest step, because a plain hardware divider finds one bit of the answer per clock cycle. That is why it
pays to ask for 8 fraction bits and not for 16.

## Why each memory has its own clock

Microseconds are too fine for a memory of a minute. If a gap of 200 µs is rounded to the clock of the slow memory, it becomes "no time has
passed", every time, and the memory never fades. The usual way out is a table fine enough for the shortest gap, which means thousands of
numbers. Here each memory keeps the time that has not made a full tick yet, and adds it to the next gap. No time is lost, and four numbers
are enough.

## To take it further

On Windows or Linux with Vitis HLS, run `run_hls.tcl` inside this folder. The script was written from AMD's documentation and **has not
been run**, so expect to fix something. It targets the Artix-7 on an Arty A7-100T board, first without directives and then with a pipeline.
Put the reports into `hls/reports/`, and only then write down cycles, resources or megahertz.

Watch the *initiation interval*. Each trade needs the memories left by the one before, so a pipeline may not take a new trade in every
cycle. It should not matter much: the busiest second in the open data had 5,408 trades, and at 100 MHz that leaves 18,000 cycles for
each on average.

```bash
bash hls/csim.sh                                        # C simulation on made-up trades
python research/experiments/10_hardware_check.py        # on the busiest September day of each coin
```
