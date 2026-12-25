#pragma once
// One small engine per model. All of them keep the same promise:
//   wait(us)      let time pass
//   trade(side)   count a trade, 0 = buy, 1 = sell
//   forecast()    the imbalance to expect over the next 5 seconds, ready at any moment
// The weights come from Python (hawkesflow/export.py). Half-lives are powers of two in microseconds.
#include <cmath>
#include <cstdint>
#include <vector>

inline double imbalance(double buys, double sells) {            // never divide by less than one trade
    const double n = buys + sells;
    return (buys - sells) / (n > 1.0 ? n : 1.0);
}

// 2^(-us / 2^P) without calling exp(), exact to double precision. Whole half-lives come from one table. The fraction
// has at most 27 bits, 9 for each of three small tables, which all fit in the fastest cache.
struct Halving {
    double whole[64], a[512], b[512], c[512];
    Halving() {
        for (int i = 0; i < 64; ++i) whole[i] = std::exp2(-i);
        for (int i = 0; i < 512; ++i) {
            a[i] = std::exp2(-i / 512.0); b[i] = std::exp2(-i / 262144.0); c[i] = std::exp2(-i / 134217728.0);
        }
    }
    double operator()(uint32_t us, int P) const {
        const uint32_t n = us >> P, f = (us & ((1u << P) - 1)) << (27 - P);
        return n > 63 ? 0.0 : whole[n] * a[f >> 18] * b[f >> 9 & 511] * c[f & 511];
    }
};
inline const Halving halving;

template <int... P> struct Memory {                             // fading counts of buys and sells, one pair per half-life
    static constexpr int K = sizeof...(P);
    double z[2][K] = {};
    void wait(uint32_t us) {
        int k = 0;
        for (const double d : {halving(us, P)...}) { z[0][k] *= d; z[1][k] *= d; ++k; }
    }
    void trade(int side) { for (double& x : z[side]) x += 1.0; }
};

struct LastWindow {                                             // B1: a ring of the trades of the last 5 seconds
    static constexpr uint64_t SPAN = 5'000'000;
    static constexpr size_t SIZE = 1 << 18;                     // far more trades than 5 seconds ever held
    double line[2] = {};
    std::vector<uint64_t> ring = std::vector<uint64_t>(SIZE);   // time * 2 + side
    uint64_t now = 0, head = 0, tail = 0;
    double n[2] = {};
    void load(const double* w) { line[0] = w[0]; line[1] = w[1]; }
    void wait(uint32_t us) {
        now += us;
        for (; tail != head && (ring[tail % SIZE] >> 1) + SPAN <= now; ++tail) n[ring[tail % SIZE] & 1] -= 1.0;
    }
    void trade(int side) { ring[head++ % SIZE] = now << 1 | uint64_t(side); n[side] += 1.0; }
    double forecast() const { return line[0] + line[1] * imbalance(n[0], n[1]); }
};

template <int P> struct MovingRate : Memory<P> {                // B2
    double line[2] = {};
    void load(const double* w) { line[0] = w[0]; line[1] = w[1]; }
    double forecast() const { return line[0] + line[1] * imbalance(this->z[0][0], this->z[1][0]); }
};

template <int L> struct Var {                                   // B3: linear in the counts of the last L steps
    static constexpr uint64_t STEP = 5'000'000;
    double line[2] = {}, c[2] = {}, w[2][2][L] = {}, n[2][L] = {};   // lag 0 is the step in progress
    uint64_t now = 0, end = STEP;
    void load(const double* p) {
        line[0] = *p++; line[1] = *p++;
        for (int i = 0; i < 2; ++i) { c[i] = *p++; for (int j = 0; j < 2; ++j) for (int l = 0; l < L; ++l) w[i][j][l] = *p++; }
    }
    void wait(uint32_t us) {
        for (now += us; now > end; end += STEP)
            for (auto& side : n) { for (int l = L - 1; l > 0; --l) side[l] = side[l - 1]; side[0] = 0.0; }
    }
    void trade(int side) { n[side][0] += 1.0; }
    double forecast() const {                                   // means what it should only at the end of a step
        double e[2] = {c[0], c[1]};
        for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) for (int l = 0; l < L; ++l) e[i] += w[i][j][l] * n[j][l];
        return line[0] + line[1] * imbalance(e[0] > 0 ? e[0] : 0.0, e[1] > 0 ? e[1] : 0.0);
    }
};

template <int... P> struct MultiSpeed : Memory<P...> {          // B4: one division per half-life
    static constexpr int K = sizeof...(P);
    double w[K + 1] = {};
    void load(const double* p) { for (double& x : w) x = *p++; }
    double forecast() const {
        double f = w[0];
        for (int k = 0; k < K; ++k) f += w[k + 1] * imbalance(this->z[0][k], this->z[1][k]);
        return f;
    }
};

template <int... P> struct Hawkes : Memory<P...> {              // H1, H2, H3: twice the multiplications, one division
    static constexpr int K = sizeof...(P);
    double line[2] = {}, c[2] = {}, w[2][2][K] = {};
    void load(const double* p) {
        line[0] = *p++; line[1] = *p++;
        for (int i = 0; i < 2; ++i) { c[i] = *p++; for (int j = 0; j < 2; ++j) for (int k = 0; k < K; ++k) w[i][j][k] = *p++; }
    }
    double forecast() const {
        double e[2] = {c[0], c[1]};
        for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) for (int k = 0; k < K; ++k) e[i] += w[i][j][k] * this->z[j][k];
        return line[0] + line[1] * imbalance(e[0], e[1]);
    }
};

// Same-side trades within `gap` of each other are one burst, and a burst counts once. Time still passes for each of them.
template <class Model> struct Engine {
    Model model; uint32_t gap, since = 0; int last = 2;
    void tick(uint32_t us) { model.wait(us); since += us; }
    double trade(uint32_t us, int side) {
        tick(us);
        if (side != last || since >= gap) model.trade(side);
        last = side; since = 0;
        return model.forecast();
    }
};
