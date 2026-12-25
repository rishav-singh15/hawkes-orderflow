// Runs every engine over a file of trades and writes the forecast each one makes at the end of every step.
// Usage: replay weights.txt events.bin out.bin          (hawkesflow/export.py calls it)
#include "models.hpp"

template <int Z, int W, int D, int T, int Q> using WholeB4 = FixedMultiSpeed<Z, W, D, T, Q, B4_SPEEDS>;
template <int Z, int W, int D, int T, int Q> using WholeHawkes = FixedHawkes<Z, W, D, T, Q, HAWKES_SPEEDS>;

int main(int argc, char** argv) {
    if (argc != 4) { std::puts("usage: replay weights.txt events.bin out.bin"); return 2; }
    const Weights w = read_weights(argv[1]); const auto events = read_events(argv[2]);
    std::ofstream out(argv[3], std::ios::binary);
    const auto run = [&](auto engine, const char* name) {
        std::vector<double> f;
        for (const Event& e : events) {
            if (e.what == 2) { engine.tick(e.us); f.push_back(engine.model.forecast()); } else engine.trade(e.us, int(e.what));
        }
        out.write(reinterpret_cast<const char*>(f.data()), std::streamsize(f.size() * sizeof(double)));
        std::puts(name);
    };
    for_each_model(w, run);

    // Whole-number versions of the two chosen models. The first is generous, the others cut one thing at a time.
    // Python writes their weights a second time, under the names "b4" and "hawkes".
#define WHOLE(Z, W, D, T, Q) \
    run(make<WholeB4<Z, W, D, T, Q>>(w.at("b4")), "b4/Z" #Z "W" #W "D" #D "T" #T "Q" #Q); \
    run(make<WholeHawkes<Z, W, D, T, Q>>(w.at("hawkes")), "hawkes/Z" #Z "W" #W "D" #D "T" #T "Q" #Q);
    WHOLE(16, 16, 18, 10, 16)
    WHOLE(12, 16, 18, 10, 16) WHOLE(10, 16, 18, 10, 16) WHOLE(8, 16, 18, 10, 16) WHOLE(6, 16, 18, 10, 16) WHOLE(4, 16, 18, 10, 16) WHOLE(2, 16, 18, 10, 16)
    WHOLE(16, 12, 18, 10, 16) WHOLE(16, 10, 18, 10, 16) WHOLE(16, 8, 18, 10, 16) WHOLE(16, 6, 18, 10, 16) WHOLE(16, 4, 18, 10, 16)
    WHOLE(16, 16, 14, 10, 16) WHOLE(16, 16, 12, 10, 16) WHOLE(16, 16, 10, 10, 16) WHOLE(16, 16, 8, 10, 16) WHOLE(16, 16, 6, 10, 16)
    WHOLE(16, 16, 18, 8, 16) WHOLE(16, 16, 18, 6, 16) WHOLE(16, 16, 18, 4, 16) WHOLE(16, 16, 18, 2, 16) WHOLE(16, 16, 18, 1, 16)
    WHOLE(16, 16, 18, 10, 12) WHOLE(16, 16, 18, 10, 10) WHOLE(16, 16, 18, 10, 8) WHOLE(16, 16, 18, 10, 6) WHOLE(16, 16, 18, 10, 4)
#ifdef B4_DESIGN                                                // the chosen bits, e.g. -DB4_DESIGN=6,6,6,2,8
    run(make<WholeB4<B4_DESIGN>>(w.at("b4")), "b4/design");
    run(make<WholeHawkes<HAWKES_DESIGN>>(w.at("hawkes")), "hawkes/design");
#endif
}
