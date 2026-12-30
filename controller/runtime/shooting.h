#pragma once

#include "online/search.h"
#include "state.h"

namespace rt {
inline codemimic::online::SearchSettings settings(int workers, int budget, int rounds) {
    codemimic::online::SearchSettings cfg{};
    cfg.budget = budget;
    cfg.iterations = rounds;
    cfg.workers = workers;
    cfg.structured = 1;
    for (int j = 0; j < 24; ++j) {
        const auto& motor = minisim::detail::links[j+1];
        cfg.lower[j] = motor.lower;
        cfg.upper[j] = motor.upper;
        cfg.effort[j] = motor.torque;
        cfg.speed[j] = speed[j];
        cfg.kp[j] = kp(j);
        cfg.kd[j] = kd(j);
    }
    return cfg;
}

class Shooting {
    codemimic::online::Search search;
    unsigned by_rollouts[257]{};
public:
    struct Solution { float targets[24*codemimic::online::horizon]; };
    Shooting(int workers, int budget, int rounds = 4) : search(settings(workers, budget, rounds)) {}
    void reset() { search.reset(0); }
    void set_evaluator(codemimic::online::Evaluate fn, void* context) { search.set_evaluator(fn, context); }
    int plan(const Request& input, Solution& out) {
        minisim::State start;
        std::copy_n(input.state.x, 31, start.x);
        std::copy_n(input.state.v, 30, start.v);
        minisim::Contact feet;
        // A fresh target cannot affect the robot during the 14 ms transport delay.
        for (int i = 0; i < 7; ++i) minisim::step(start, input.previous, feet, .002f, .88f);
        for (int i = 0; i < 10*input.stride; ++i) minisim::step(start, input.held, feet, .002f, .88f);
        const int done = search.plan(start, input.window[input.stride], out.targets, input.deadline);
        ++by_rollouts[done/8];
        return done;
    }
    unsigned plans(int rollouts) const { return by_rollouts[rollouts/8]; }

    class Feedback {
        Command command{};
        double start = 0, due = 0;
        Solution active{};
        const Solution* waiting = nullptr;
        bool ready = false;
    public:
        void reset(const State& state) { command = hold(state.x+7); }
        const State& planning_state(const State& state) const { return state; }
        void use(const Solution& plan, double time) { waiting = &plan; due = time; }
        Command tick(const State&, double time) {
            if (waiting && time+1e-9 >= due) {
                active = *waiting;
                start = due;
                waiting = nullptr;
                ready = true;
            }
            if (ready) {
                const int step = std::min(int((time-start)*50+1e-7), codemimic::online::horizon-1);
                std::copy_n(active.targets + 24*step, 24, command.q);
            }
            return command;
        }
    };
};
} // namespace rt
