// The neural Hawkes process as a small library for Python (research/neuralflow/engine.py). Compile with -DCELLS=16.
//   run     goes through the trades of a day and writes down its hidden state at every step. With `paths` it also asks the network
//           what it expects: from every step it plays the next seconds that many times, and counts
//   loglik  the log-likelihood of a day of trades
#include "rivals.hpp"
using Net = NeuralHawkes<CELLS>;

struct Dice { uint64_t s; double operator()() { s += 0x9e3779b97f4a7c15; uint64_t z = s; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9; z = (z ^ (z >> 27)) * 0x94d049bb133111eb; return double((z ^ (z >> 31)) >> 11) * 0x1.0p-53; } };

// The rates of buys and sells for a hidden state h
static float softplus(const Net& m, float x) { return m.scale * (x > 20 ? x : std::log1p(std::exp(x))); }
static void rates(const Net& m, const float* h, double* out) {
    for (int k = 0; k < 2; ++k) out[k] = double(softplus(m, m.base[k] + add_up<CELLS>([&](int j) { return m.rates[k][j] * h[j]; })));
}

// What the network expects of the next seconds: the average over possible futures, played trade by trade. out: buys and sells of the even futures, then of the
// odd ones. The two halves know nothing of each other, so the difference between them tells how much of the answer is only noise.
static void expect(const Net& start, float since, double seconds, int paths, Dice& dice, float* out) {
    if (!paths) return;
    Net m = start; double sum[4] = {}, r[2]; float now[CELLS], end[CELLS];
    for (int p = 0; p < paths; ++p) {
        std::copy(start.c, start.c + CELLS, m.c); std::copy(start.target, start.target + CELLS, m.target); std::copy(start.decay, start.decay + CELLS, m.decay); std::copy(start.gate, start.gate + CELLS, m.gate);
        double left = seconds, *mine = sum + 2 * (p % 2); float idle = since; m.look(idle + float(left), now, end); m.look(idle, now, m.h);
        for (;;) {
            // Until the next trade each input moves steadily towards its value at the end of the window, so the larger of the two is a safe ceiling.
            const auto top = [&](int k) { return softplus(m, m.base[k] + add_up<CELLS>([&](int j) { return std::max(m.rates[k][j] * m.h[j], m.rates[k][j] * end[j]); })); };
            const double ceiling = double(top(0)) + double(top(1)), step = -std::log(1 - dice()) / ceiling;
            if ((left -= step) <= 0) break;
            idle += float(step); m.look(idle, now, m.h); rates(m, m.h, r); const double u = dice() * ceiling;
            mine[0] += r[0] / ceiling; mine[1] += r[1] / ceiling;               // the chance of a trade counts, not the throw: less noise
            if (u < r[0] + r[1]) { m.trade_at(now, u < r[0] ? 0 : 1); idle = 0; m.look(float(left), now, end); m.look(0, now, m.h); }
        }
    }
    for (int k = 0; k < 4; ++k) out[k] = float(sum[k] / ((paths + 1 - k / 2) / 2));
}

extern "C" {
long state_size() { return sizeof(Net) / sizeof(float); }
long weight_count() { return Net::SIZE; }
void fresh(float* state, const double* w) { Net m; m.load(w); std::memcpy(state, &m, sizeof m); }
void run(float* state, double* last, long n, const double* t, const int8_t* side, long steps, const double* grid, double seconds, int paths, uint64_t seed, float* out) {
    Net& m = *reinterpret_cast<Net*>(state); Dice dice{seed}; long i = 0;
    for (long g = 0; g <= steps; ++g) {                                         // one row per step: what expect() writes, and the hidden state
        for (; i < n && (g == steps || t[i] <= grid[g]); ++i) { m.update(float(t[i] - *last), side[i]); *last = t[i]; }
        if (g == steps) break;
        float now[CELLS], *row = out + g * (4 + CELLS); const float idle = float(grid[g] - *last);
        m.look(idle, now, row + 4); expect(m, idle, seconds, paths, dice, row);
    }
}
// x, w: the points and weights of a quadrature on [0, 1]. They are spread over the logarithm of the time since the last trade.
double loglik(float* state, double* last, long n, const double* t, const int8_t* side, int points, const double* x, const double* w) {
    Net& m = *reinterpret_cast<Net*>(state); constexpr double EPS = 1e-3; double sum = 0, r[2]; float now[CELLS], h[CELLS];
    for (long i = 0; i < n; ++i) {
        const double dt = t[i] - *last, grow = std::log1p(dt / EPS);
        for (int j = 0; j < points; ++j) { const double s = EPS * std::expm1(grow * x[j]); m.look(float(s), now, h); rates(m, h, r); sum -= (r[0] + r[1]) * w[j] * grow * (s + EPS); }
        m.look(float(dt), now, m.h); rates(m, m.h, r); sum += std::log(r[side[i]]); m.trade_at(now, side[i]); *last = t[i];
    }
    return sum;
}
}
