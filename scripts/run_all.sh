#!/usr/bin/env bash
# Every number in results/, from nothing, in the order the project was done.
#   bash scripts/run_all.sh          Part 1. Needs about 4 GB of downloads and 6 GB of disk
#   bash scripts/run_all.sh 2        Part 2, after Part 1
# See the README for how long they took me. Part 1 repeats the locked test into results/07_final_test_again.json and leaves the first run alone.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1      # the scripts already run side by side
run() { echo "== $(date +%H:%M) $*"; .venv/bin/python "research/experiments/$1" "${@:2}"; }
both() { run "$1" BTCUSDT "${@:2}" & local first=$!; run "$1" ETHUSDT "${@:2}"; wait "$first"; }

if [ "${1:-1}" = 2 ]; then
    .venv/bin/python -m pip install -q -e ".[part2,chip]"
    for x in 11_fake_markets 12_open_the_box 13_settings 14_all_models 15_timing 16_fixed_point 17_chip 19_figures; do run $x.py; done
    echo "== $(date +%H:%M) done"; exit
fi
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
