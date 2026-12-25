#pragma once
// The line-up, and the files that Python hands over. Settings that must be known at compile time come from
// config/final.yaml: hawkesflow/export.py passes them as -DB2_HALF_LIFE=... and so on. The values here are only defaults.
#include "engine.hpp"
#include "fixed.hpp"
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

#ifndef B2_HALF_LIFE
#define B2_HALF_LIFE 22
#endif
#ifndef B3_LAGS
#define B3_LAGS 32
#endif
#ifndef B4_SPEEDS
#define B4_SPEEDS 18, 22, 26
#endif
#ifndef HAWKES_SPEEDS
#define HAWKES_SPEEDS 14, 18, 22, 26
#endif

struct Event { uint32_t us, what; };                            // time since the event before; 0 buy, 1 sell, 2 end of a step

inline std::vector<Event> read_events(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    std::vector<Event> v(size_t(f.tellg()) / sizeof(Event));
    f.seekg(0); f.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * sizeof(Event)));
    return v;
}

using Weights = std::map<std::string, std::vector<double>>;     // name -> burst gap in microseconds, then the weights
inline Weights read_weights(const char* path) {
    Weights out; std::ifstream f(path); std::string line, name;
    while (std::getline(f, line)) { std::istringstream s(line); s >> name; for (double x; s >> x;) out[name].push_back(x); }
    return out;
}

template <class Model> Engine<Model> make(const std::vector<double>& w) {
    Engine<Model> e{{}, uint32_t(w[0])}; e.model.load(w.data() + 1); return e;
}

// Calls f(engine, name) for every model on the ladder of forecasters.py.
template <class F> void for_each_model(const Weights& w, F f) {
    f(make<LastWindow>(w.at("B1")), "B1");
    f(make<MovingRate<B2_HALF_LIFE>>(w.at("B2")), "B2");
    f(make<Var<B3_LAGS>>(w.at("B3")), "B3");
    f(make<MultiSpeed<22, 26>>(w.at("B4:2")), "B4:2");
    f(make<MultiSpeed<18, 22, 26>>(w.at("B4:3")), "B4:3");
    f(make<MultiSpeed<14, 18, 22, 26>>(w.at("B4:4")), "B4:4");
    f(make<MultiSpeed<10, 14, 18, 22, 26>>(w.at("B4:5")), "B4:5");
    f(make<MultiSpeed<8, 11, 14, 17, 20, 23, 26>>(w.at("B4:7")), "B4:7");
    f(make<Hawkes<22>>(w.at("H1:1")), "H1:1");
    f(make<Hawkes<22, 26>>(w.at("H2:2")), "H2:2");
    f(make<Hawkes<18, 22, 26>>(w.at("H2:3")), "H2:3");
    f(make<Hawkes<14, 18, 22, 26>>(w.at("H2:4")), "H2:4");
    f(make<Hawkes<10, 14, 18, 22, 26>>(w.at("H2:5")), "H2:5");
    f(make<Hawkes<8, 11, 14, 17, 20, 23, 26>>(w.at("H2:7")), "H2:7");
}
