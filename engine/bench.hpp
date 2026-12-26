#pragma once
// How both parts time an engine: on real gaps and sides, in order.
//
// latency     Each trade has to wait for the forecast before it, so this is the time from a trade to its forecast.
// throughput  A plain loop. The CPU works on several trades at once, so this is lower. It is not the reaction time.
// tail        Latency of batches of 64 trades, because one trade is too short to time. The clock's own cost is removed.
//
// Every engine starts on a cache line of its own. The networks read 64 bytes at once, and a read that touches two lines takes longer. Without this
// the same network needed 10 to 25% more time in one run than in the next.
#include "models.hpp"
#include <algorithm>
#include <chrono>

using Clock = std::chrono::steady_clock;
inline double ns(Clock::duration d) { return std::chrono::duration<double, std::nano>(d).count(); }
inline double sink = 0;                                               // keeps the compiler from deleting the work

template <class E> void bench(E fresh, const std::vector<Event>& ev, const char* name) {
    constexpr int REPEATS = 15, BATCH = 64;
    std::vector<double> latency, throughput, tail;
    double clock_cost = 1e9;
    for (int i = 0; i < 1000; ++i) { const auto a = Clock::now(), b = Clock::now(); clock_cost = std::min(clock_cost, ns(b - a)); }
    for (int r = -2; r < REPEATS; ++r) {                        // the first two rounds only warm things up
        alignas(64) E e = fresh; double f = 0; auto t0 = Clock::now();
        for (const Event& x : ev) f += e.trade(x.us, int(x.what));
        const double plain = ns(Clock::now() - t0) / double(ev.size()); sink += f;
        e = fresh; f = 0; t0 = Clock::now();
        for (const Event& x : ev) f = e.trade(x.us + uint32_t(f > 1e6), int(x.what));     // never true, but the CPU has to check
        const double chained = ns(Clock::now() - t0) / double(ev.size()); sink += f;
        if (r >= 0) { throughput.push_back(plain); latency.push_back(chained); }
    }
    alignas(64) E e = fresh; double f = 0;
    for (size_t i = 0; i + BATCH <= ev.size(); i += BATCH) {
        const auto t0 = Clock::now();
        for (size_t j = i; j < i + BATCH; ++j) f = e.trade(ev[j].us + uint32_t(f > 1e6), int(ev[j].what));
        tail.push_back(std::max(0.0, ns(Clock::now() - t0) - clock_cost) / BATCH);
    }
    sink += f;
    const auto at = [](std::vector<double> v, double q) { std::sort(v.begin(), v.end()); return v[size_t(q * double(v.size() - 1))]; };
    std::printf("%s %.2f %.2f %.2f %.2f %.2f %.2f %.2f\n", name, at(latency, .5), at(latency, 0), at(latency, 1), at(throughput, .5),
                at(tail, .5), at(tail, .99), at(tail, .999));
}
