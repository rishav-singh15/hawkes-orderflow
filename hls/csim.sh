#!/usr/bin/env bash
# C simulation without Vitis: compiles the hardware function with AMD's open-source integer types and checks it bit for bit.
# The first run downloads those headers (100 KB, Apache licence) from github.com/Xilinx/HLS_arbitrary_Precision_Types.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
if [ ! -d build/ap_types ]; then
    curl -sSL -o build/ap_types.zip https://github.com/Xilinx/HLS_arbitrary_Precision_Types/archive/refs/heads/master.zip
    unzip -q build/ap_types.zip -d build && mv build/HLS_arbitrary_Precision_Types-master build/ap_types
fi
# The two -D flags skip AMD's headers for complex numbers. Nothing here needs them, and the Mac's standard library rejects them.
c++ -O2 -std=c++17 -w -D__AP_INT_SPECIAL_H__ -D__AP_FIXED_SPECIAL_H__ -isystem build/ap_types/include testbench.cpp forecast.cpp -o build/testbench
build/testbench "$@"
