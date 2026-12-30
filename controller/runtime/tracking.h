#pragma once

#include "online/mpc.h"
#include "state.h"

namespace rt {
namespace online = codemimic::online;

inline constexpr double MOTOR_GAIN = .5;

inline online::Limits mpc_limits() {
    online::Limits limits;
    limits.ankle_faces << -2.026, 1.768, 1.389, .8;
    for (int j = 0; j < 24; ++j) {
        const auto& motor = minisim::detail::links[j+1];
        // Recover the URDF's six decimals from minisim's float storage.
        limits.lower[j] = std::round(double(motor.lower)*1e6)/1e6;
        limits.upper[j] = std::round(double(motor.upper)*1e6)/1e6;
        limits.effort[j] = motor.torque;
        limits.speed[j] = speed[j];
        limits.kp[j] = MOTOR_GAIN*kp(j);
        limits.kd[j] = MOTOR_GAIN*kd(j);
    }
    return limits;
}

class Tracking {
    static online::TrackerLimits limits() {
        const auto l = mpc_limits();
        return {l.lower, l.upper, l.effort, l.kp, l.kd};
    }
    online::Tracker tracker{limits()};
    const online::Trajectory* waiting = nullptr;
    Command stand{};
    double measured = 0;
public:
    void reset(const State& state) {
        tracker.reset();
        waiting = nullptr;
        stand = hold(state.x+7);
        for (int j = 0; j < 24; ++j) {
            stand.kp[j] *= MOTOR_GAIN;
            stand.kd[j] *= MOTOR_GAIN;
        }
    }
    void use(const online::Trajectory& trajectory, double) { waiting = &trajectory; }

    // First filter the measurement against the old path; switching to the new path
    // then preserves the latest filtered position and velocity, even after a late solve.
    Command tick(const State& state, double t) {
        measured = std::max(0., t-.005);
        codemimic::Pose x = Eigen::Map<const codemimic::Pose>(state.x);
        x.head<2>().setZero();  // no absolute horizontal measurement
        tracker.observe(x, Eigen::Map<const online::Velocity>(state.v), measured);
        if (waiting) {
            tracker.use(*waiting);
            waiting = nullptr;
        }
        if (!tracker.ready()) return stand;
        const auto u = tracker.command(online::Tracker::DELAY);
        Command out;
        for (int j = 0; j < 24; ++j) {
            out.q[j] = u.q[j];
            out.dq[j] = u.dq[j];
            out.tau[j] = u.tau[j];
            out.kp[j] = u.kp[j];
            out.kd[j] = u.kd[j];
        }
        return out;
    }

    State planning_state(const State&) const {
        State s;
        s.time = measured;
        std::copy_n(tracker.pose().data(), 31, s.x);
        std::copy_n(tracker.rate().data(), 30, s.v);
        return s;
    }
};
} // namespace rt
