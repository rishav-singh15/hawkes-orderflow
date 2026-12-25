"""What the data looks like, day by day, and how easily it could fool a Hawkes model. Open days only.

python research/experiments/01_data_report.py BTCUSDT"""
import sys
import numpy as np
from hawkesflow import runlog
from hawkesflow.data import clean, days, read_raw, splits, to_arrays
from hawkesflow.evaluate import DAY
from hawkesflow.model import branching_ratio, fit

def ratio(t, side, T=DAY):
    return branching_ratio(fit(t, side, T)["A"])

def describe(symbol, date, last_id):
    raw = read_raw(symbol, date).sort_values("agg_id"); df = clean(raw)
    t, side = to_arrays(df, date); gap = np.diff(t)
    # Two orders glued into one event: the price repeats or turns back, which a single order cannot do.
    same = (np.diff(raw.ts) == 0) & (np.diff(raw.buyer_is_maker.astype(int)) == 0)
    away = np.where(raw.buyer_is_maker.to_numpy()[1:], -1, 1) * np.diff(raw.price)
    event = np.cumsum(np.r_[True, ~same]) - 1
    ids = raw.agg_id.to_numpy()
    raw_t, raw_side = (raw.ts.to_numpy() - raw.ts.iloc[0]) / 1e6 + t[0], raw.buyer_is_maker.to_numpy().astype(int)
    row = dict(date=date, events=len(df), raw_rows=len(raw), buys=round(float((side == 0).mean()), 4),
               median_gap_ms=round(float(np.median(gap)) * 1e3, 3), gaps_under_1ms=round(float((gap < 1e-3).mean()), 4),
               busiest_second=int(np.bincount(t.astype(int)).max()), longest_gap_s=round(float(gap.max()), 2),
               missing_ids=int((np.diff(ids) != 1).sum() + (last_id is not None and ids[0] != last_id + 1)),
               glued_events=round(len(np.unique(event[1:][same & (away <= 0)])) / len(df), 6),
               ratio_merged=round(ratio(t, side), 4), ratio_unmerged=round(ratio(raw_t, raw_side), 4))
    print(row, flush=True)
    return row, ids[-1], df["rows"].to_numpy()

def fake_excitation(rate, rows_per_event, T=20_000.0, seeds=5):
    """Trades with no self-excitation at all, at this market's average rate, damaged in the usual ways."""
    out = {}
    for seed in range(seeds):
        rng = np.random.default_rng(seed); n = rng.poisson(rate * T)
        t, side, k = np.sort(rng.uniform(0, T, n)), rng.integers(0, 2, n), rng.choice(rows_per_event, n)
        cases = {"clean": (t, side), "orders split into rows": (np.repeat(t, k), np.repeat(side, k)),
                 "stamps cut to 1 ms": (np.floor(t * 1e3) / 1e3, side), "stamps cut to 50 ms": (np.floor(t * 20) / 20, side),
                 "stamps cut to 100 ms": (np.floor(t * 10) / 10, side)}
        for name, (a, b) in cases.items(): out.setdefault(name, []).append(ratio(a, b, T))
    return {name: [round(float(np.mean(v)), 3), round(float(np.max(v)), 3)] for name, v in out.items()}

if __name__ == "__main__":
    symbol = sys.argv[1]; table, last, rows = [], None, None
    for part in ("pilot", "develop", "validation"):
        for i, date in enumerate(days(*splits()[part])):
            row, last, rows = describe(symbol, date, None if i == 0 and part != "validation" else last)
            table.append(dict(part=part, **row))
    rate = np.mean([r["events"] for r in table]) / DAY
    fake = fake_excitation(rate, rows)
    print(f"average rate {rate:.2f} events/s\nfake excitation (mean, worst of 5 seeds):", fake)
    runlog.save(f"01_data_report_{symbol}", dict(symbol=symbol, half_lives_us="2^8 2^12 2^16 2^20 2^24"),
                average_rate_per_s=round(rate, 3), fake_excitation_mean_and_max=fake,
                columns=list(table[0]), days=[list(r.values()) for r in table])
