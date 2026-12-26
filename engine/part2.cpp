// All engines of Part 2 in one program. research/neuralflow/export.py compiles it and writes the files.
// Usage: part2 replay weights.txt events.bin out.bin      the forecast of every engine at the end of every step, to compare with Python
//        part2 bench weights.txt events.bin               how long each one takes from a trade to its forecast
// Sizes that must be known at compile time come from research/neuralflow/settings.yaml as -D flags. The values here are only defaults.
#include "rivals.hpp"
#include "models.hpp"
#include "bench.hpp"
#include <cstring>

#ifndef DAMPED
#define DAMPED DampedBoth<18, 19, 21, 23, 26>
#endif
#ifndef NET
#define NET SmallNet<16, DampedMemory<18, 19, 21, 23, 26>>
#endif
#ifndef TREES
#define TREES Trees<DampedMemory<18, 19, 21, 23, 26>>
#endif
#ifndef GRU
#define GRU Gru<16>
#endif
#ifndef NEURAL
#define NEURAL NeuralHawkes<16>
#endif

// Calls f(engine, name) for every engine that has weights in the file.
template <class F> void for_each_engine(const Weights& w, F f) {
    const auto go = [&](auto model, const char* name) { if (w.count(name)) f(make<decltype(model)>(w.at(name)), name); };
    go(MultiSpeed<18, 22, 26>{}, "regression"); go(DampedDifference<19, 22, 26>{}, "differences"); go(DAMPED{}, "damped");
    go(NET{}, "net"); go(TREES{}, "trees"); go(GRU{}, "gru"); go(NEURAL{}, "neural");
}

int main(int argc, char** argv) {
    if (argc < 4) { std::puts("usage: part2 replay weights.txt events.bin out.bin | part2 bench weights.txt events.bin"); return 2; }
    const Weights w = read_weights(argv[2]); auto events = read_events(argv[3]);
    if (!std::strcmp(argv[1], "bench")) {
        events.erase(std::remove_if(events.begin(), events.end(), [](const Event& e) { return e.what == 2; }), events.end());
        std::puts("model latency latency_min latency_max throughput tail_p50 tail_p99 tail_p999");
        for_each_engine(w, [&](auto engine, const char* name) { bench(engine, events, name); });
        return sink == 42.0;
    }
    std::ofstream out(argv[4], std::ios::binary);
    const auto run = [&](auto engine, const char* name) {
        std::vector<double> f; for (const Event& e : events) { if (e.what == 2) { engine.tick(e.us); f.push_back(engine.model.forecast()); } else engine.trade(e.us, int(e.what)); }
        out.write(reinterpret_cast<const char*>(f.data()), std::streamsize(f.size() * sizeof(double))); std::puts(name);
    };
    for_each_engine(w, run);
#ifdef BITS                                                     // the differences in whole numbers, one -DBITS="WHOLE(...) WHOLE(...)" per study
#define WHOLE(Z, W, D, T, R, M, Q) run(make<FixedDamped<Z, W, D, T, R, M, Q, 19, 22, 26>>(w.at("differences")), "Z" #Z "W" #W "D" #D "T" #T "R" #R "M" #M "Q" #Q);
    BITS
#endif
}
