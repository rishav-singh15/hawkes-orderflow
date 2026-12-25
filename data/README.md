# Data

Nothing is stored here in git. The trades come from the public archive of
[Binance Vision](https://data.binance.vision), spot `aggTrades`, daily files. No account is needed.

```bash
python scripts/get_data.py pilot          # 7 days, two coins, 0.4 GB, about a minute
python scripts/get_data.py develop        # 62 days, 1.3 GB
python scripts/get_data.py validation     # 30 days, 0.7 GB
```

Each file is checked against Binance's own checksum. The first run also writes a cleaned copy, which later runs read.
The test days are refused here on purpose; only the final test opens them.

**Terms.** Binance provides these files under CC BY-NC-SA 4.0 and its
[dataset terms](https://data.binance.vision/Binance_Vision-Terms_of_Use.pdf) (I read version 1.1 of 21 December 2026).
Research and open educational projects are allowed. Selling signals, commercial use and passing the files on are not.
By downloading you accept those terms, so read them yourself.
