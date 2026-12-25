"""python scripts/get_data.py pilot            (or develop, validation)

The test days are refused here on purpose. research/experiments/07_final_test.py is the only place that opens them."""
import sys
from hawkesflow.data import days, load_day, splits

part, cfg = sys.argv[1], splits()
for symbol in cfg["symbols"]:
    for day in days(*cfg[part]):
        df = load_day(symbol, day)
        print(symbol, day, f"{len(df):,} events, {(df['side'] == 0).mean():.1%} buys")
