#pragma once
// The multi-speed regression as one hardware function: a trade goes in, a forecast comes out.
// The widths were chosen by research/experiments/08_fixed_point.py: together they cost 0.2% of R2 on the validation days
// and 0.04% on the locked ones (results/08_fixed_point_*.json).
#include <ap_int.h>

namespace hw {
constexpr int K = 3, SH[K] = {18, 22, 26};              // half-lives of 2^18, 2^22 and 2^26 us: 0.26 s, 4.2 s, 67 s
constexpr int Z = 6, W = 6, D = 6, T = 2, Q = 8;        // fraction bits of memory, weight, decay; clock ticks; forecast
constexpr int WHOLE = 20;                               // whole part of a memory: room for a million trades

typedef ap_uint<WHOLE + Z> memory_t;
typedef ap_int<W + 4> weight_t;                         // from -8 up to 8
typedef ap_int<Q + 6> forecast_t;                       // Q fraction bits
}

// us: microseconds since the last trade.  side: 0 buy, 1 sell.  w: weights, the constant first.  burst_us: the burst gap.
void forecast(ap_uint<32> us, ap_uint<1> side, const hw::weight_t w[hw::K + 1], ap_uint<32> burst_us, hw::forecast_t& out);
