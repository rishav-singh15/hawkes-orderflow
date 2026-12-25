// Same steps as Engine<FixedMultiSpeed> in engine/fixed.hpp, with exact bit widths. testbench.cpp checks that every output
// is identical. No directives here: get it right first, then let run_hls.tcl add the pipeline.
#include "forecast.hpp"
using namespace hw;

static const ap_uint<D + 1> DECAY[1 << T] = {           // 2^(-i / 2^T) with D fraction bits
#include "decay_table.inc"
};

void forecast(ap_uint<32> us, ap_uint<1> side, const weight_t w[K + 1], ap_uint<32> burst_us, forecast_t& out) {
    static memory_t z[2][K];                            // fading counts, all zero at power-up
    static ap_uint<32> left[K];                         // time that has not added up to a clock tick yet
    static ap_uint<2> last = 2;                         // side of the last trade, 2 = none so far

    const bool counts = side != last || us >= burst_us;
    last = side;
    ap_int<W + Q + 8> sum = ap_int<W + Q + 8>(w[0]) << Q;

speeds:
    for (int k = 0; k < K; ++k) {
        const ap_uint<33> time = ap_uint<33>(left[k]) + us;
        const ap_uint<33> ticks = time >> (SH[k] - T);
        left[k] = time & ((ap_uint<33>(1) << (SH[k] - T)) - 1);
        const ap_uint<33> halvings = ticks >> T;
        const ap_uint<D + 1> d = DECAY[ticks & ((1 << T) - 1)];
    sides:
        for (int j = 0; j < 2; ++j) {
            const ap_uint<WHOLE + Z + D + 1> product = z[j][k] * d;
            memory_t faded = halvings > 31 ? ap_uint<WHOLE + Z + D + 1>(0) : ap_uint<WHOLE + Z + D + 1>(product >> (D + int(halvings)));
            if (counts && side == j) faded += memory_t(1) << Z;
            z[j][k] = faded;
        }
        const ap_int<WHOLE + Z + 2> buys = z[0][k], sells = z[1][k], total = buys + sells, one = 1 << Z;
        const ap_int<WHOLE + Z + 2 + Q> top = ap_int<WHOLE + Z + 2 + Q>(buys - sells) << Q;
        const ap_int<Q + 2> imbalance = top / (total > one ? total : one);       // the only division, between -1 and 1
        sum += w[k + 1] * imbalance;
    }
    out = sum >> W;
}
