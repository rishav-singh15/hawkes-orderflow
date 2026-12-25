"""Download, check and clean Binance SPOT aggTrades. Spot, not futures: futures rows are lumped into
100 ms windows, and tests/test_model.py shows that this alone can fake self-excitation."""
import hashlib, io, zipfile
from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]           # the repo folder, so scripts run from anywhere
BASE = "https://data.binance.vision/data/spot/daily/aggTrades"
COLS = ["agg_id", "price", "qty", "first_id", "last_id", "ts", "buyer_is_maker", "best_match"]

def splits():
    return yaml.safe_load((ROOT / "config/splits.yaml").read_text())

def days(start, end):
    a, b = date.fromisoformat(str(start)), date.fromisoformat(str(end))
    return [(a + timedelta(i)).isoformat() for i in range((b - a).days + 1)]

def guard(day, unlock=False):
    """Refuse to touch the locked test days by accident."""
    lo, hi = splits()["test"]
    if str(lo) <= day <= str(hi) and not unlock:
        raise PermissionError(f"{day} is a locked test day. Pass unlock=True only for the final run.")

def download(symbol, day, out=ROOT / "data/raw"):
    name = f"{symbol}-aggTrades-{day}.zip"
    path = Path(out) / name
    if path.exists():
        return path
    url = f"{BASE}/{symbol}/{name}"
    want = requests.get(url + ".CHECKSUM", timeout=60)
    want.raise_for_status()
    blob = requests.get(url, timeout=600)
    blob.raise_for_status()
    if hashlib.sha256(blob.content).hexdigest() != want.text.split()[0]:
        raise IOError(f"checksum mismatch: {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")                  # rename at the end, so a stopped run leaves no half file
    part.write_bytes(blob.content)
    part.rename(path)
    return path

def clean(raw):
    """One row per aggressive order: merge rows that share a timestamp and a side.

    Binance already joins the fills of one order at one price. An order that eats through several
    prices still shows up as several rows with the same microsecond stamp, and left alone those
    look like trades exciting each other."""
    df = raw.sort_values("agg_id", kind="stable")
    ts = df["ts"].to_numpy(np.int64)
    if not (10**15 <= ts.min() and ts.max() < 10**16):
        raise ValueError("timestamps are not in microseconds: use spot data from 2025-01-01 onwards")
    if (np.diff(ts) < 0).any():
        raise ValueError("timestamps go backwards")
    side = df["buyer_is_maker"].to_numpy(bool).astype(np.int8)   # buyer is maker -> the seller was aggressive
    new = np.r_[True, (np.diff(ts) != 0) | (np.diff(side) != 0)]
    g = np.cumsum(new) - 1
    return pd.DataFrame({
        "ts_us": ts[new], "side": side[new],                     # side: 0 = buy, 1 = sell
        "qty": np.bincount(g, df["qty"].to_numpy(float)),
        "rows": np.bincount(g).astype(np.int32)})                # how many raw rows went into this event

def read_raw(symbol, day, unlock=False):
    """The day's file as Binance publishes it, before any merging."""
    guard(day, unlock)
    z = zipfile.ZipFile(download(symbol, day))
    text = z.read(z.namelist()[0])
    header = 0 if text[:1].isalpha() else None
    return pd.read_csv(io.BytesIO(text), header=header, names=COLS)

def load_day(symbol, day, unlock=False):
    """Cleaned events of one UTC day. Downloads on first use, then reads a local copy."""
    guard(day, unlock)
    pq = ROOT / "data/clean" / symbol / f"{day}.parquet"
    if pq.exists():
        return pd.read_parquet(pq)
    df = clean(read_raw(symbol, day, unlock))
    pq.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(pq, index=False)
    return df

def to_arrays(df, day):
    """Seconds since midnight UTC, and side."""
    t0 = pd.Timestamp(day, tz="UTC").value // 1000
    return (df["ts_us"].to_numpy(np.int64) - t0) / 1e6, df["side"].to_numpy(np.int64)

def merge_bursts(gap_ms):
    """Same-side trades that follow each other within `gap_ms` become one event, stamped with the first one's time.

    A burst is usually one decision that reaches the market in pieces. Counting every piece makes any model
    that learns from event counts chase milliseconds. This is the one change that helped Hawkes (log, entry 8)."""
    def change(t, side):
        far = np.diff(t) > gap_ms * 1e-3 - 0.5e-6        # stamps are whole microseconds; half of one absorbs rounding
        new = np.r_[True, far | (np.diff(side) != 0)]
        return t[new], side[new]
    return change if gap_ms else None
