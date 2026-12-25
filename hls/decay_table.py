"""Writes decay_table.inc for the widths in forecast.hpp.          python hls/decay_table.py"""
import re
from pathlib import Path
here = Path(__file__).parent
bits = {k: int(v) for k, v in re.findall(r"\b([ZWDTQ]) = (\d+)", (here / "forecast.hpp").read_text())}
rows = [round(2 ** (bits["D"] - i / 2 ** bits["T"])) for i in range(2 ** bits["T"])]
(here / "decay_table.inc").write_text("".join(", ".join(map(str, rows[i:i + 16])) + ",\n" for i in range(0, len(rows), 16)))
