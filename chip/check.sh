#!/usr/bin/env bash
# Does a circuit say exactly what its whole-number engine says? Yosys turns the Verilog into C++, and testbench.cpp compares.
#   bash chip/check.sh damped                    200,000 made-up trades
#   bash chip/check.sh regression                the same for the circuit with dividers. BITS=3 before it: three bits of an answer per clock cycle, not two
#   AFTER=1 bash chip/check.sh damped 20000      the circuit after synthesis, as a net of real lookup tables, flip-flops and multipliers. Takes minutes
#   bash chip/check.sh damped weights.txt events.bin          real trades, written by research/experiments/17_chip.py
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p build
top=$1; shift; python=${PYTHON:-python}; yosys=$(command -v yosys || true)
if [ -n "$yosys" ]; then share=$(yosys-config --datdir)                              # an installed Yosys, or the one from PyPI
else yosys=yowasp-yosys; share=$("$python" -c 'import importlib.util as u, pathlib as p; print(p.Path(u.find_spec("yowasp_yosys").origin).parent / "share")'); fi
name=$top; steps="read_verilog -sv $top.v"; define=-DDAMPED
if [ "$top" = regression ]; then name=$top${BITS:-2}; steps="$steps; chparam -set BITS ${BITS:-2} $top"; define=-DREGRESSION; fi
steps="$steps; hierarchy -top $top"
if [ -n "${AFTER:-}" ]; then
    "$yosys" -q -p "$steps; synth_ecp5 -noflatten -run begin:check; write_verilog -noattr build/$name.net.v" > /dev/null
    steps="read_verilog -sv -D NO_INCLUDES +/ecp5/cells_sim.v mult18x18d.v build/$name.net.v; hierarchy -top $top; proc; flatten; opt -full"; name=$name.after
fi
"$yosys" -q -p "$steps; proc; opt; clean; write_cxxrtl -g0 build/$name.cc" > /dev/null
c++ -O1 -std=c++17 -w -I"$share/include/backends/cxxrtl/runtime" $define -DCIRCUIT="\"build/$name.cc\"" testbench.cpp -o "build/$name"
"build/$name" "$@"
