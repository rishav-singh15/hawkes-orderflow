#!/usr/bin/env bash
# Every number in results/, from nothing, in the order the project was done:   bash scripts/run_all.sh
# Needs about 4 GB of downloads and 6 GB of disk. See the README for how long it took me.
# It repeats the locked test into results/07_final_test_again.json and leaves the first run alone.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1      # the scripts already run side by side
run() { echo "== $(date +%H:%M) $*"; .venv/bin/python "research/experiments/$1" "${@:2}"; }
both() { run "$1" BTCUSDT "${@:2}" & local first=$!; run "$1" ETHUSDT "${@:2}"; wait "$first"; }

run 00_pilot.py
both 01_data_report.py > /dev/null
both 02_baselines.py; both 02_baselines.py 10
both 03_hawkes.py;    both 03_hawkes.py 10
both 04_puzzle.py
run 05_choose.py develop; run 05_choose.py
run 06_timing.py
run 07_final_test.py validation
run 07_final_test.py test --again
run 08_fixed_point.py; run 08_fixed_point.py test
run 10_hardware_check.py
run 09_figures.py
echo "== $(date +%H:%M) done"
