// Feeds the same trades to the hardware function and to the reference engine. Every output has to be identical.
// Usage: testbench [how many]                  made-up trades, 200,000 if not said, so no market data is needed
//        testbench weights.txt events.bin      real ones, written by research/hawkesflow/export.py
#include "forecast.hpp"
#include "../engine/models.hpp"
#include <cstdlib>
#include <random>

int main(int argc, char** argv) {
    std::vector<double> w = {0, 0.031, 0.118, 0.204, 0.267}; w[0] = 10'000;       // burst gap, then the constant and K weights
    w.resize(hw::K + 2, 0.1);
    std::vector<Event> events;
    if (argc == 3) { w = read_weights(argv[1]).at("b4"); events = read_events(argv[2]); }
    else {
        std::mt19937 rng(1);                                                      // gaps from 0 us to 33 s, all sizes alike
        for (int i = 0, n = argc == 2 ? std::atoi(argv[1]) : 200'000; i < n; ++i) {
            const uint32_t size = uint32_t(rng() % 26), us = uint32_t(rng()) & ((1u << size) - 1);
            events.push_back({us, uint32_t(rng() & 1u)});
        }
    }
    auto reference = make<FixedMultiSpeed<hw::Z, hw::W, hw::D, hw::T, hw::Q, B4_SPEEDS>>(w);
    hw::weight_t bits[hw::K + 1];
    for (int k = 0; k <= hw::K; ++k) {
        bits[k] = hw::weight_t(whole(w[k + 1], hw::W));
        if (bits[k].to_int64() != whole(w[k + 1], hw::W)) { std::puts("a weight does not fit"); return 2; }
    }
    size_t n = 0, wrong = 0;
    for (const Event& e : events) {
        if (e.what == 2) continue;                                                // the hardware only sees trades
        hw::forecast_t out; forecast(e.us, ap_uint<1>(e.what), bits, ap_uint<32>(uint32_t(w[0])), out);
        reference.trade(e.us, int(e.what));
        wrong += out.to_int64() != reference.model.raw(); ++n;
    }
    std::printf("%zu trades, %zu outputs differ from the reference\n", n, wrong);
    return wrong != 0;
}
