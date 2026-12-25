# What the data is, and how it could fool us

**Source.** Every aggressive trade on Binance spot for BTCUSDT and ETHUSDT, from the public archive at
[data.binance.vision](https://data.binance.vision). Spot files have carried microsecond stamps
[since 1 January 2025](https://github.com/binance/binance-public-data/). This page covers the open days only: 1 to 7
June, and 1 July to 30 September 2026. That is 99 days per coin. October and November were not touched to write it.

**One event is one order, as far as we can tell.** Binance joins the fills of one order
[at one price](https://developers.binance.com/docs/binance-spot-api-docs/faqs/spot_glossary). An order that eats
through several prices still shows up as several rows. I merge rows that share a microsecond and a side.

| Per day | BTCUSDT: lowest, middle, highest | ETHUSDT: lowest, middle, highest |
|---|---|---|
| Events after merging | 147,000 · 467,000 · 1,458,000 | 79,000 · 386,000 · 1,780,000 |
| Share of buys | 43% · 53% · 70% | 43% · 51% · 59% |
| Middle gap between events | 4.7 · 42 · 320 ms | 1.0 · 8.6 · 439 ms |
| Gaps under 1 ms | 6% · 19% · 37% | 10% · 29% · 50% |
| Busiest second | 147 · 556 · 5,408 events | 218 · 814 · 3,720 events |
| Longest silence | 4.5 · 8.7 · 13.5 s | 6.2 · 15.2 · 28.5 s |

No trade ID is missing on any of the 198 files, so no day is left out. Weekends have about 60% of the trades of a
weekday.

## Three ways this data can lie

**Split orders look like self-excitation.** I made trades with no self-excitation at all, at the real average rate,
damaged them in the usual ways, and fitted the model. The true answer is 0 every time.

| Damage | BTC rate | ETH rate |
|---|---|---|
| None | 0.04 | 0.03 |
| Orders split into rows, as often as in the real files | **0.47** | **0.47** |
| Stamps cut to 1 ms | 0.04 | 0.03 |
| Stamps cut to 50 ms | 0.13 | 0.11 |
| Stamps cut to 100 ms, as in Binance futures files | **0.23** | **0.21** |

*Branching ratio, average of five simulations. The clean case is not exactly 0 because a slow memory looks a bit
like a base rate; its worst run gave 0.12.*

**The branching ratio is not a constant of the market.** I expected 0.8 to 0.9 every day. On BTC it runs from 0.63 to
1.00, and only 48 of 99 days fall in that band. ETH is the same story. Values near 1 come on days with big changes in
activity, which is what Filimonov and Sornette warned about. So I use the number to compare days, and I do not
claim that it measures how much of the market is driven by itself.

**Merging is not perfect either.** A single order can only push the price one way, so a merged event whose price
repeats or turns back must hold at least two orders. That is under 0.2% of BTC events on every day before 30 August.
After that it goes up to 2% on the worst day. I first suspected the exchange's clock, but the stamps still have full
microsecond detail. The cases are bursts of separate orders filled at one price in the same microsecond, often at a
round number such as 78,500.00. Stop orders going off together would look like this. They count as one event here.

## What the data cannot tell us

- Who traded, or why. Two orders in the same microsecond cannot always be told apart.
- Anything about the order book: no quotes, no queue, no cancelled orders.
- What the exchange's own delay was. The stamp is when the trade was matched, not when anyone outside could see it.
- Anything beyond one exchange and two coins that move together. ETH is a second look, not independent proof.

Numbers: `results/01_data_report_BTCUSDT.json` and `results/01_data_report_ETHUSDT.json`.
