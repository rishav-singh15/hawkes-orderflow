#!/usr/bin/env bash
# Does this project work on this computer? run it once after unzipping:   bash scripts/check.sh
#   1. finds a Python that is new enough, and a C++ compiler
#   2. installs everything into .venv, inside this folder
#   3. runs the tests of both parts, the hardware check and one small run on real trades, and compares it with my numbers
# Downloads about 500 MB and takes about 1.5 GB of disk, all inside this folder.
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONPATH="$PWD/research"; PY=""
for p in python3.13 python3.12 python3.11 python3.10 python3.14 python3; do
    if command -v "$p" >/dev/null && "$p" -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 14))' 2>/dev/null; then PY=$p; break; fi
done
if [ -z "$PY" ]; then
    echo "This needs Python 3.10 to 3.14. A Mac on its own often has only 3.9."
    echo "Install 3.13 from https://www.python.org/downloads/ (or: brew install python@3.13) and run this again."; exit 1
fi
if ! c++ --version >/dev/null 2>&1; then
    echo "No C++ compiler. On a Mac run: xcode-select --install   and then this script again."; exit 1
fi

echo "== 1/5  $($PY --version), $(c++ --version | head -1)"
[ -d .venv ] || "$PY" -m venv .venv
echo "== 2/5  installing (two or three minutes)"
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -e ".[dev,part2,chip]" || {
    echo "Something that only Part 2 needs is not made for this computer. Its tests will be skipped."; .venv/bin/python -m pip install -q -e ".[dev]"; }
echo "== 3/5  tests (three to five minutes)"
.venv/bin/python -m pytest -q
echo "== 4/5  hardware function against the reference engine"
bash hls/csim.sh
echo "== 5/5  four real days of BTCUSDT (downloads 106 MB the first time)"
if ! .venv/bin/python research/experiments/00_pilot.py --check; then
    echo "The tests passed, but this last step did not. If the error above is about the network, data.binance.vision cannot be reached from here."; exit 1
fi
echo
echo "OK: everything works on this computer."
