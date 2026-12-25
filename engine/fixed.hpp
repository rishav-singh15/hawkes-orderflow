#pragma once
// The same forecasts with whole numbers only, the way a chip would do them. This file is the reference for hls/top.cpp.
//   Z  fraction bits of a memory        W  fraction bits of a weight
//   D  fraction bits of a decay factor  T  clock ticks per half-life, as a power of two
//   Q  fraction bits of an imbalance and of the forecast
#include <cmath>
#include <cstdint>

// Each memory has its own coarse clock with 2^T ticks per half-life, and carries the leftover microseconds over to the
// next trade. Without the leftover, a slow memory would round every short gap to "no time has passed" and never fade.
// With it, one table of 2^T numbers serves all half-lives.
template <int Z, int D, int T, int... P> struct FixedMemory {
    static constexpr int K = sizeof...(P), SH[K] = {P...};
    uint64_t z[2][K] = {};
    uint32_t left[K] = {}, table[1 << T];
    FixedMemory() { for (int i = 0; i < 1 << T; ++i) table[i] = uint32_t(std::llround(std::exp2(D - i / double(1 << T)))); }
    void wait(uint32_t us) {
        for (int k = 0; k < K; ++k) {
            uint32_t ticks;
            if (SH[k] > T) {
                left[k] += us; ticks = left[k] >> (SH[k] - T); left[k] &= (1u << (SH[k] - T)) - 1;
            } else ticks = us << (T - SH[k]);
            const uint32_t halvings = ticks >> T, d = table[ticks & ((1u << T) - 1)];
            for (auto& side : z) side[k] = halvings > 31 ? 0 : (side[k] * d) >> (D + halvings);     // rounds down
        }
    }
    void trade(int side) { for (uint64_t& x : z[side]) x += 1ull << Z; }
};

inline int64_t whole(double x, int bits) { return std::llround(std::ldexp(x, bits)); }

// (a - b) / (a + b) with Q fraction bits, dividing by at least one trade. a and b carry F fraction bits.
template <int Q, int F> int64_t ratio(int64_t a, int64_t b) {
    const int64_t n = a + b, one = int64_t(1) << F;
    return ((a - b) << Q) / (n > one ? n : one);
}

template <int Z, int W, int D, int T, int Q, int... P> struct FixedMultiSpeed : FixedMemory<Z, D, T, P...> {
    static constexpr int K = sizeof...(P);
    int64_t w[K + 1] = {};
    void load(const double* p) { for (int k = 0; k <= K; ++k) w[k] = whole(p[k], W); }
    int64_t raw() const {
        int64_t f = w[0] << Q;
        for (int k = 0; k < K; ++k) f += w[k + 1] * ratio<Q, Z>(this->z[0][k], this->z[1][k]);
        return f >> W;
    }
    double forecast() const { return std::ldexp(double(raw()), -Q); }
};

template <int Z, int W, int D, int T, int Q, int... P> struct FixedHawkes : FixedMemory<Z, D, T, P...> {
    static constexpr int K = sizeof...(P);
    int64_t line[2] = {}, c[2] = {}, w[2][2][K] = {};
    void load(const double* p) {
        for (int64_t& x : line) x = whole(*p++, W);
        for (int i = 0; i < 2; ++i) { c[i] = whole(*p++, W); for (auto& side : w[i]) for (int64_t& x : side) x = whole(*p++, W); }
    }
    int64_t raw() const {
        int64_t e[2];
        for (int i = 0; i < 2; ++i) {
            e[i] = c[i] << Z;
            for (int j = 0; j < 2; ++j) for (int k = 0; k < K; ++k) e[i] += w[i][j][k] * int64_t(this->z[j][k]);
            e[i] >>= W;                                         // back to Z fraction bits, so the division stays small
        }
        return ((line[0] << Q) + line[1] * ratio<Q, Z>(e[0], e[1])) >> W;
    }
    double forecast() const { return std::ldexp(double(raw()), -Q); }
};
