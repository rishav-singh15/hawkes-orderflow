// Feeds the same trades to a circuit and to the whole-number engine that it copies. Every output has to be identical, bit for bit.
// Yosys turns the Verilog into the C++ class that is included here (chip/check.sh does it).
// Usage: testbench [how many]                  made-up trades, 200,000 if not said, so no market data is needed
//        testbench weights.txt events.bin      real ones, written by research/experiments/17_chip.py
#include CIRCUIT
#include "../engine/damped.hpp"
#include "../engine/models.hpp"
#include <cstdlib>
#include <random>

#ifdef DAMPED
using Chip = cxxrtl_design::p_damped; using Reference = FixedDamped<9, 10, 7, 4, 6, 3, 8, 19, 22, 26>;
constexpr const char* NAME = "differences"; constexpr int WIDTH = 16, FRACTION = 10, OUT = 16;             // bits of a weight, its fraction bits, bits of the output
const std::vector<double> MADE_UP = {0, 0.013, 0.031, 0.0043};                                             // burst gap, constant, weights
#else
using Chip = cxxrtl_design::p_regression; using Reference = FixedMultiSpeed<6, 6, 6, 2, 8, 18, 22, 26>;
constexpr const char* NAME = "regression"; constexpr int WIDTH = 10, FRACTION = 6, OUT = 14;
const std::vector<double> MADE_UP = {3'000, 0.031, 0.118, 0.204, 0.267};
#endif

struct Circuit {
    Chip chip;
    void clock() { chip.p_clk.template set<bool>(false); chip.step(); chip.p_clk.template set<bool>(true); chip.step(); }
    Circuit(const std::vector<double>& w) {
        uint64_t bits = 0; for (size_t k = w.size() - 1; k > 0; --k) bits = bits << WIDTH | (uint64_t(whole(w[k], FRACTION)) & ((1u << WIDTH) - 1));
        chip.p_weights.template set<uint64_t>(bits); chip.p_start.template set<bool>(false);
#ifndef DAMPED
        chip.p_burst__us.set<uint32_t>(uint32_t(w[0]));
#endif
        chip.p_reset.template set<bool>(true); clock(); clock(); chip.p_reset.template set<bool>(false);
    }
    int trade(uint32_t us, uint32_t side, int& cycles) {
        chip.p_us.template set<uint32_t>(us); chip.p_side.template set<uint32_t>(side);
        chip.p_start.template set<bool>(true); clock(); chip.p_start.template set<bool>(false);
        for (cycles = 1; !chip.p_done.template get<bool>(); ++cycles) clock();
        const int raw = chip.p_out.template get<uint16_t>(); return raw >= 1 << (OUT - 1) ? raw - (1 << OUT) : raw;
    }
};

int main(int argc, char** argv) {
    std::vector<double> w = MADE_UP; std::vector<Event> events;
    if (argc == 3) { w = read_weights(argv[1]).at(NAME); events = read_events(argv[2]); }
    else {
        std::mt19937 rng(1);                                                      // gaps from 0 us to 33 s, all sizes alike, and runs on one side
        uint32_t side = 0;
        for (int i = 0, n = argc == 2 ? std::atoi(argv[1]) : 200'000; i < n; ++i) {
            const uint32_t size = uint32_t(rng() % 26); if (rng() % 4 == 0) side = uint32_t(rng() & 1u);
            events.push_back({uint32_t(rng()) & ((1u << size) - 1), side});
        }
    }
    for (size_t k = 1; k < w.size(); ++k) if (std::abs(whole(w[k], FRACTION)) >= 1 << (WIDTH - 1)) { std::puts("a weight does not fit"); return 2; }
    auto reference = make<Reference>(w); Circuit circuit(w); size_t n = 0, wrong = 0; int cycles = 0;
    for (const Event& e : events) {
        if (e.what == 2) continue;                                                // the circuit only sees trades
        const int out = circuit.trade(e.us, e.what, cycles); reference.trade(e.us, int(e.what));
        wrong += out != reference.model.raw(); ++n;
    }
    std::printf("%zu trades, %zu outputs differ from the reference, %d clock cycles each\n", n, wrong, cycles);
    return wrong != 0;
}
