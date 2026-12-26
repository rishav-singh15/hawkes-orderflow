#pragma once
// The machine learning rivals of Part 2. Same promise as in engine.hpp: wait(us), trade(side), forecast().
// The weights come from Python as one flat list of numbers, in the order in which load() reads them.
#include "damped.hpp"
#include <algorithm>
#include <array>
#include <cstring>

// exp, tanh, the sigmoid and log(1 + x) for floats, right to about 6 digits. They are plain arithmetic, so the compiler can do several at once.
inline float exp_(float x) {
    x = std::min(std::max(x, -87.0f), 88.0f);
    const float k = float(int(x * 1.44269504f + (x < 0 ? -0.5f : 0.5f))), r = (x - k * 0.693359375f) + k * 2.12194440e-4f;
    const float p = 1 + r * (1 + r * (0.5f + r * (0.166666667f + r * (0.0416666667f + r * (0.00833333333f + r * 0.00138888889f)))));
    const int bits = (int(k) + 127) << 23; float two; std::memcpy(&two, &bits, 4); return p * two;
}
inline float tanh_(float x) { return 1 - 2 / (exp_(2 * x) + 1); }
inline float sigmoid(float x) { return 1 / (1 + exp_(-x)); }
inline float log1p_(float x) {                                              // for x >= 0.   1 + x = m * 2^k with m between 0.71 and 1.41
    x += 1; int bits; std::memcpy(&bits, &x, 4); const int k = (bits - 0x3f3504f3) >> 23; bits -= k << 23; float m; std::memcpy(&m, &bits, 4);
    const float s = (m - 1) / (m + 1), q = s * s;
    return float(k) * 0.693147181f + 2 * s * (1 + q * (0.333333333f + q * (0.2f + q * (0.142857143f + q * 0.111111111f))));
}

// term(0) + ... + term(D - 1), in up to 16 lanes side by side. In a plain loop every addition has to wait for the one before it.
template <int D, class F> inline float add_up(F term) {
    constexpr int L = D < 16 ? D : 16; static_assert(D % L == 0 && (L & (L - 1)) == 0); float lane[L] = {};
    for (int j = 0; j < D; j += L) for (int i = 0; i < L; ++i) lane[i] += term(j + i);
    for (int n = L / 2; n; n /= 2) for (int i = 0; i < n; ++i) lane[i] += lane[i + n];
    return lane[0];
}

// g += h[0] * U[0] + ... + h[D - 1] * U[D - 1], four rows at a time, because writing g back costs as much as a multiplication
template <int D, int N> inline void add_rows(float* g, const float* h, const float (&U)[D][N]) {
    int j = 0;
    for (; j + 4 <= D; j += 4) {
        const float a = h[j], b = h[j + 1], c = h[j + 2], d = h[j + 3]; const float *A = U[j], *B = U[j + 1], *C = U[j + 2], *E = U[j + 3];
        for (int k = 0; k < N; ++k) g[k] += a * A[k] + b * B[k] + c * C[k] + d * E[k];
    }
    for (; j < D; ++j) for (int k = 0; k < N; ++k) g[k] += h[j] * U[j][k];
}

template <int N> void read(const double*& p, float (&x)[N]) { for (float& v : x) v = float(*p++); }

// The continuous-time LSTM of Mei and Eisner (2017) with D cells, as trained in research/neuralflow/neural.py.
template <int D> struct NeuralHawkes {
    float W[2][7 * D], U[D][7 * D], bias[7 * D], rates[2][D], base[2], out[D], out0, scale;
    float c[D] = {}, target[D] = {}, decay[D], gate[D] = {}, idle = 0, h[D] = {};
    static constexpr int SIZE = 2 * 7 * D + D * 7 * D + 7 * D + 2 * D + 2 + D + 2;
    NeuralHawkes() { std::fill(decay, decay + D, 1.0f); }
    void load(const double* p) {
        read(p, W[0]); read(p, W[1]); for (auto& row : U) read(p, row);
        read(p, bias); read(p, rates[0]); read(p, rates[1]); read(p, base); read(p, out); out0 = float(*p++); scale = float(*p++);
    }
    void look(float dt, float* now, float* h) const {                       // cells and hidden state dt seconds after the last trade
        for (int j = 0; j < D; ++j) { now[j] = target[j] + (c[j] - target[j]) * exp_(-decay[j] * dt); h[j] = gate[j] * tanh_(now[j]); }
    }
    void update(float dt, int side) { float now[D]; look(dt, now, h); trade_at(now, side); }
    // h has to belong to the same moment. noinline: built into a longer loop, GCC 13 makes a copy of this that takes twice as long.
    __attribute__((noinline)) void trade_at(const float* now, int side) {
        float g[7 * D];
        for (int k = 0; k < 7 * D; ++k) g[k] = W[side][k] + bias[k];
        add_rows(g, h, U);
        for (int k = 0; k < 5 * D; ++k) g[k] = sigmoid(g[k]);
        for (int j = 0; j < D; ++j) {
            const float z = tanh_(g[5 * D + j]);
            c[j] = g[D + j] * now[j] + g[j] * z; target[j] = g[3 * D + j] * target[j] + g[2 * D + j] * z;
            gate[j] = g[4 * D + j]; decay[j] = exp_(std::min(g[6 * D + j], 9.0f));
        }
    }
    float read_out(const float* h) const { return out0 + add_up<D>([&](int j) { return out[j] * h[j]; }); }
    void wait(uint32_t us) { idle += float(us) * 1e-6f; }
    void trade(int side) { update(idle, side); idle = 0; }
    double forecast() const { float now[D], h[D]; look(idle, now, h); return read_out(h); }
};

// A GRU that reads the buys and sells of every second.
template <int D> struct Gru {
    static constexpr uint32_t STEP = 1'000'000;
    static constexpr int SIZE = 3 * (2 * D + D * D + D) + D + 1;
    float W[3][2][D], U[3][D][D], bias[3][D], out[D], out0;                 // the three: update gate, reset gate, new value
    float h[D] = {}, n[2] = {}, logs[2] = {}; uint32_t now = 0;             // logs: log(1 + n), what the network sees
    void load(const double* p) {
        for (int k = 0; k < 3; ++k) { read(p, W[k][0]); read(p, W[k][1]); for (auto& row : U[k]) read(p, row); read(p, bias[k]); }
        read(p, out); out0 = float(*p++);
    }
    void layer(int k, const float* from, float* g) const {
        for (int i = 0; i < D; ++i) g[i] = bias[k][i] + logs[0] * W[k][0][i] + logs[1] * W[k][1][i];
        add_rows(g, from, U[k]);
    }
    void step(float* next) const {
        float z[D], r[D], v[D], kept[D]; layer(0, h, z); layer(1, h, r);
        for (int i = 0; i < D; ++i) { z[i] = sigmoid(z[i]); kept[i] = h[i] * sigmoid(r[i]); }
        layer(2, kept, v); for (int i = 0; i < D; ++i) next[i] = h[i] + z[i] * (tanh_(v[i]) - h[i]);
    }
    void wait(uint32_t us) { for (now += us; now > STEP; now -= STEP) { float next[D]; step(next); std::copy(next, next + D, h); n[0] = n[1] = logs[0] = logs[1] = 0; } }
    void trade(int side) { logs[side] = log1p_(n[side] += 1); }
    double forecast() const { float next[D]; step(next); return out0 + add_up<D>([&](int i) { return out[i] * next[i]; }); }
};

// What the small network and the trees see: for every half-life the imbalance, and how much was going on. M: which kind of memory.
template <class M> struct Features : M {
    static constexpr int K = M::K;
    std::array<float, 2 * K> features() const {
        std::array<float, 2 * K> x;
        for (size_t k = 0; k < K; ++k) x[k] = float(imbalance(this->z[0][k], this->z[1][k]));
        for (size_t k = 0; k < K; ++k) x[K + k] = log1p_(float(this->z[0][k] + this->z[1][k]));
        return x;
    }
};

template <int H, class M> struct SmallNet : Features<M> {                   // two hidden layers of H, plus a straight line past them
    static constexpr int N = 2 * M::K;
    float mean[N], unit[N], line[N], line0, A[N][H], a[H], B[H][H], b[H], out[H];
    void load(const double* p) {
        read(p, mean); read(p, unit); read(p, line); line0 = float(*p++); for (auto& r : A) read(p, r);
        read(p, a); for (auto& r : B) read(p, r);
        read(p, b); read(p, out);
    }
    double forecast() const {
        auto x = this->features(); float f = line0, u[H], v[H]; std::copy(a, a + H, u); std::copy(b, b + H, v);
        for (size_t i = 0; i < N; ++i) { x[i] = (x[i] - mean[i]) * unit[i]; f += line[i] * x[i]; }
        add_rows(u, x.data(), A); for (float& g : u) g = std::max(g, 0.0f);
        add_rows(v, u, B);
        return f + add_up<H>([&](int k) { return out[k] * std::max(v[k], 0.0f); });
    }
};

template <class M> struct Trees : Features<M> {                             // boosted trees, plus the regression that they start from
    struct Node { double cut; int16_t what, left, right; };                 // what < 0: a leaf, and `cut` is its value
    std::vector<Node> nodes; std::vector<int> roots; double line[M::K + 1];
    void load(const double* p) {
        for (double& x : line) x = *p++;
        roots.resize(size_t(*p++)); nodes.resize(size_t(*p++)); for (int& r : roots) r = int(*p++);
        for (Node& n : nodes) { n.what = int16_t(*p++); n.cut = *p++; n.left = int16_t(*p++); n.right = int16_t(*p++); }
    }
    double forecast() const {
        const auto x = this->features(); double f = line[0]; for (size_t k = 0; k < size_t(M::K); ++k) f += line[k + 1] * double(x[k]);
        for (const int r : roots) {
            const Node* tree = &nodes[size_t(r)], *n = tree;
            while (n->what >= 0) n = tree + (double(x[size_t(n->what)]) <= n->cut ? n->left : n->right);
            f += n->cut;
        }
        return f;
    }
};
