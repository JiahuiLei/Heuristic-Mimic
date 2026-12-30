#pragma once

#include "minisim/r1.hpp"

namespace codemimic::online {

constexpr int horizon = 20; // 50 Hz
constexpr int tracked = 14;
constexpr int knots = 5;
constexpr int joints = 24;

struct Reference {
    float pos[tracked][3];
    float rotation[tracked][9];
    float target[joints];
    float velocity[joints];
};

struct SearchSettings {
    float kp[joints], kd[joints], lower[joints], upper[joints], speed[joints], effort[joints];
    int budget, iterations, workers, structured;
    float cap = 1.f; // fraction of rated joint torque
};

using Spline = float[knots][joints];
// A backend fills costs for a prefix of complete eight-candidate blocks.
// Input buffers live for one call; the caller owns the backend context.
using Evaluate = int (*)(void*, const SearchSettings&, const minisim::State&, const Reference*,
                         const float* previous, const Spline* proposals, int n, float* costs,
                         const float* friction, const float* mass, double deadline);

class Search {
public:
    explicit Search(const SearchSettings& settings);
    void reset(unsigned seed);
    void set_evaluator(Evaluate f, void* context) { evaluator=f; backend=context; }
    // Window starts at predicted actuation time: 24 rows [xyz,wxyz,q24].
    // Absolute CLOCK_MONOTONIC deadline in seconds, zero for unlimited.
    // Returns completed rollouts. On zero, keep the old 20 x 24 PD plan.
    int plan(const minisim::State& start, const double* poses, float* out, double deadline=0.);
    int solve(const minisim::State& start, const Reference* frames, float* out, double deadline=0.);
    void tail(const Reference* frames, float* out) const;

private:
    Evaluate evaluator=nullptr;
    void* backend=nullptr;
    static constexpr int capacity = 512;
    SearchSettings cfg;
    double history[31];
    Spline proposals[capacity], center, spread, best;
    float friction[capacity], mass[capacity];
    float costs[capacity], scale[joints], previous[joints];
    int order[capacity];
    unsigned seed;
    bool cold;
    void propose8(int index, int iteration);
    void evaluate8(int index, const minisim::State& start, const Reference* frames);
};

} // namespace codemimic::online

extern "C" void search_set_evaluator(codemimic::online::Search*, codemimic::online::Evaluate, void*);
