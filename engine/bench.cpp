// Times every engine on real gaps and sides, in order.
// Usage: bench weights.txt events.bin                   (research/experiments/06_timing.py calls it)
#include "bench.hpp"

int main(int argc, char** argv) {
    if (argc != 3) { std::puts("usage: bench weights.txt events.bin"); return 2; }
    const Weights w = read_weights(argv[1]); auto ev = read_events(argv[2]);
    ev.erase(std::remove_if(ev.begin(), ev.end(), [](const Event& e) { return e.what == 2; }), ev.end());
    std::puts("model latency latency_min latency_max throughput tail_p50 tail_p99 tail_p999");
    for_each_model(w, [&](auto engine, const char* name) { bench(engine, ev, name); });
    if (sink == 42.0) std::puts("");
}
