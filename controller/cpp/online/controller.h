#pragma once

#include <array>

#include "dynamics.h"

namespace codemimic::online {
// A solution of the planner. Fixed size: copy it between threads without allocation.
struct Trajectory {
    static constexpr int STEPS = 112, KNOTS = 20;
    static constexpr double DT = 0.004;
    double time = 0;  // s, instant of step 0: when the state it starts from was measured
    std::array<Pose,STEPS> x;
    std::array<Vec<30>,STEPS> v;
    std::array<Joints,STEPS> u;  // applied torque, PD included
    std::array<V2,STEPS> load;   // vertical floor force per foot over the weight
    std::array<Mat<24,60>,KNOTS> gains;
    std::array<int,KNOTS> starts;  // first step of each knot
};

struct MotorTargets { Joints q, dq, tau, kp, kd; };

struct TrackerLimits { Joints lower, upper, effort, kp, kd; };

// The 250 Hz part. Between two solutions it follows the newest one with its own gains.
// The trajectory predicts the state; only the deviation from it is measured and filtered.
// Per tick: observe(x, v, time of the measurement), then command(delay). For a solve: take state() of this tick.
class Tracker {
public:
    static constexpr double DELAY = 0.014;  // s from the measurement to the motor

    explicit Tracker(const TrackerLimits& limits) : lim_(limits) {}
    void reset();
    // A later solution for any time up to now. It is copied. The filtered state does not jump.
    void use(const Trajectory& next);
    // The height is corrected so that the soles that carry load lie as deep in the floor as the weight presses them.
    void observe(const Pose& x, const Vec<30>& v, double time);
    MotorTargets command(double delay = DELAY) const;
    bool ready() const { return ready_; }  // false until the first use(): hold the start pose with your own gains, call no command()
    const Pose& pose() const { return pose_; }        // filtered state, start of the next solve
    const Vec<30>& rate() const { return rate_; }
    V2 load() const;  // planned floor load at the last measurement, for the velocity filter

private:
    struct Sample { Pose x; Vec<30> v; Joints u; int knot; };
    Sample at(double time) const;
    static Error difference(const Sample& plan, const Pose& x, const Vec<30>& v);

    TrackerLimits lim_;
    Trajectory plan_;
    bool ready_ = false;
    double time_ = 0, depth_ = 0;
    Error error_ = Error::Zero();
    Pose measured_, pose_;
    Vec<30> measured_rate_, rate_;
};
}  // namespace codemimic::online
