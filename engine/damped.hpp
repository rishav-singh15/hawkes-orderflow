#pragma once
// The damped regression (research/neuralflow/damped.py). A trade counts 1 / (1 + r), where r are the trades its own side has just made.
#include "engine.hpp"
#include "fixed.hpp"

// Differences only: buys and sells share one signed memory per half-life, and nothing is divided except 1 / (1 + r).
template <int FAST, int... P> struct DampedDifference {
    static constexpr int K = sizeof...(P);
    double net[K] = {}, r[2] = {}, w[K + 1] = {};
    void load(const double* p) { for (double& x : w) x = *p++; }
    void wait(uint32_t us) {
        int k = 0; for (const double d : {halving(us, P)...}) net[k++] *= d;
        const double d = halving(us, FAST); r[0] *= d; r[1] *= d;
    }
    void trade(int side) {
        const double add = (side ? -1.0 : 1.0) / (1.0 + r[side]);
        for (double& x : net) x += add;
        r[side] += 1.0;
    }
    double forecast() const { double f = w[0]; for (int k = 0; k < K; ++k) f += w[k + 1] * net[k]; return f; }
};

template <int FAST, int... P> struct DampedMemory : Memory<P...> {             // buys and sells apart, as the ratios and the networks need them
    double r[2] = {};
    void wait(uint32_t us) { Memory<P...>::wait(us); const double d = halving(us, FAST); r[0] *= d; r[1] *= d; }
    void trade(int side) { const double add = 1.0 / (1.0 + r[side]); for (double& x : this->z[side]) x += add; r[side] += 1.0; }
};

// Ratios and differences. The weights: the constant, K for the ratios, K for the differences.
template <int FAST, int... P> struct DampedBoth : DampedMemory<FAST, P...> {
    static constexpr int K = sizeof...(P);
    double w[2 * K + 1] = {};
    void load(const double* p) { for (double& x : w) x = *p++; }
    double forecast() const {
        double f = w[0];
        for (int k = 0; k < K; ++k) f += w[1 + k] * imbalance(this->z[0][k], this->z[1][k]) + w[1 + K + k] * (this->z[0][k] - this->z[1][k]);
        return f;
    }
};

// DampedDifference with whole numbers only, the reference for chip/damped.v. Z, W, D, T as in fixed.hpp.
//   R  fraction bits of r      M  the reciprocal is a table of 2^M numbers and a shift: 1 / x = 1 / (mantissa * 2^e)      Q  fraction bits of the forecast
// r stops at 4,096. Beyond 512 a trade counts for nothing anyway, and a limit lets the chip use one multiplier. Memories are signed here. A shift to the right rounds towards minus infinity, and with it a memory would creep
// to the sell side, so half a unit is added first.
template <int Z, int W, int D, int T, int R, int M, int Q, int FAST, int... P> struct FixedDamped {
    static constexpr int K = sizeof...(P), SH[K + 1] = {P..., FAST}; static constexpr uint64_t MOST = (1u << (12 + R)) - 1;
    int64_t net[K] = {}, w[K + 1] = {}; uint64_t r[2] = {};
    uint32_t left[K + 1] = {}, table[1 << T], inverse[1 << M];
    FixedDamped() {
        for (int i = 0; i < 1 << T; ++i) table[i] = uint32_t(std::llround(std::exp2(D - i / double(1 << T))));
        for (int i = 0; i < 1 << M; ++i) inverse[i] = uint32_t(std::llround(std::exp2(Z) / (1.0 + (i + 0.5) / (1 << M))));
    }
    void load(const double* p) { for (int64_t& x : w) x = whole(*p++, W); }
    void wait(uint32_t us) {
        for (int k = 0; k <= K; ++k) {
            const int s = SH[k] - T; left[k] += us; const uint32_t ticks = left[k] >> s; left[k] &= (1u << s) - 1;
            const uint32_t halvings = ticks >> T, d = table[ticks & ((1u << T) - 1)];
            if (k < K) net[k] = halvings > 31 ? 0 : (net[k] * int64_t(d) + (int64_t(1) << (D + halvings - 1))) >> (D + halvings);
            else for (uint64_t& x : r) x = halvings > 31 ? 0 : (x * d) >> (D + halvings);
        }
    }
    uint32_t reciprocal(uint32_t x) const {                                     // x >= 1 with R fraction bits
        const int e = 31 - __builtin_clz(x); return inverse[(e > M ? x >> (e - M) : x << (M - e)) & ((1u << M) - 1)] >> (e - R);
    }
    void trade(int side) {
        const int64_t add = reciprocal(uint32_t(r[side]) + (1u << R));
        for (int64_t& x : net) x += side ? -add : add;
        r[side] = r[side] + (1u << R) < MOST ? r[side] + (1u << R) : MOST;
    }
    int64_t raw() const {
        int64_t f = w[0] << Z; for (int k = 0; k < K; ++k) f += w[k + 1] * net[k];
        return f >> (W + Z - Q);
    }
    double forecast() const { return std::ldexp(double(raw()), -Q); }
};
