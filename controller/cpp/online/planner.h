#pragma once

#include "window_reference.h"

namespace codemimic::online {
// The slow thread: from the next 0.9 s of the clip and the measured state to a Trajectory for the Tracker.
class Planner {
public:
    // Two warm iterations improved held-out simulation and fit 40 ms on the backpack.
    static constexpr int FIRST_ITERATIONS = 5, ITERATIONS = 2;
    static constexpr double REFERENCE_PERIOD = 0.04;  // s between two corrections of the clip

    Planner(const Limits& limits, int threads);
    void reset();
    // x, v: Tracker::pose(), rate() at t_measured. poses: 46 clip poses at 50 Hz from t_pose0 on. Call it about every 20 ms;
    // a skipped cycle is fine. False: a fall is predicted inside the horizon; out is filled and usable all the same.
    bool solve(const Pose& x, const Rate& v, double t_measured, const double (*poses)[31], double t_pose0, Trajectory& out);

    // The correction thread owns the output until it is published. Sampling
    // only reads a finished window; the optimizer never touches its successor.
    struct Window { double time = 0; std::vector<Pose> x; std::vector<Rate> v; std::vector<Joints> u; std::vector<V2> load; };
    void correct(const double (*poses)[31], double time, Window& out);
    void sample(double t_measured, const Window& window, const Window* previous = nullptr);
    CpuChain& cpu() { return mpc_.cpu; }
    bool optimize(const Pose& x, const Rate& v, double t_measured, Trajectory& out, int iterations = ITERATIONS);

private:
    WindowReference reference_;
    Mpc mpc_;
    Window window_, before_;
    Path path_;
    std::vector<V2> load_;
    double corrected_at_ = -1;
    bool started_ = false;
    double solved_ = 0;
};
}  // namespace codemimic::online
