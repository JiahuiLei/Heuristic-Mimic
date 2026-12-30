#ifdef CODEMIMIC_PORTABLE
#include "planner.h"

namespace codemimic::online {
// The window already reserves .055 rad. Add .075 for the upper body's measured overshoot.
static Limits upper_body(Limits limits) {
    limits.lower.tail<12>().array() += .075;
    limits.upper.tail<12>().array() -= .075;
    return limits;
}

Planner::Planner(const Limits& limits, int threads)
    : reference_(upper_body(limits)), mpc_(Trajectory::DT, limits, {2,2,2,2,2,2,2,2,4,4,4,4,8,8,8,8,8,8,16,16}, threads) {
    path_.resize(mpc_.length());
    load_.resize(mpc_.length() + mpc_.lead());
}

void Planner::reset() {
    corrected_at_ = -1;
    started_ = false;
    reference_.reset();
}

void Planner::correct(const double (*poses)[31], double time, Window& out) {
    constexpr double DT = WindowReference::DT;
    int ahead = 0;
    double offset = 0;
    if (corrected_at_ >= 0) {
        const double since = time - corrected_at_;
        ahead = int(std::ceil(since/DT - 1e-6));
        offset = ahead*DT - since;
    }
    reference_.advance(poses, ahead, offset);
    corrected_at_ = out.time = time + offset;
    out.x = reference_.x();
    out.v = reference_.v();
    out.u = reference_.u();
    out.load = reference_.load();
}

bool Planner::solve(const Pose& x, const Rate& v, double t_measured, const double (*poses)[31], double t_pose0, Trajectory& out) {
    if (t_pose0-corrected_at_ >= REFERENCE_PERIOD-1e-6) {
        std::swap(before_, window_);
        correct(poses, t_pose0, window_);
        if (!started_) before_ = window_;
    }
    sample(t_measured, window_, &before_);
    return optimize(x, v, t_measured, out);
}

void Planner::sample(double t_measured, const Window& window, const Window* previous) {
    for (int i = 0; i < int(load_.size()); ++i) {
        const double t = t_measured + i*Trajectory::DT;
        const Window& w = previous && t < window.time-1e-9 ? *previous : window;
        const double k = std::clamp((t - w.time)/WindowReference::DT, 0.0, double(w.x.size() - 1));
        const int a = std::min(int(k), int(w.x.size()) - 2);
        const double f = k - a;
        load_[i] = w.load[a] + f*(w.load[a+1] - w.load[a]);
        if (i >= mpc_.length()) continue;
        path_.x[i] = w.x[a] + f*(w.x[a+1] - w.x[a]);
        path_.x[i].segment<4>(3).normalize();
        path_.v[i] = w.v[a] + f*(w.v[a+1] - w.v[a]);
        path_.u[i] = w.u[a] + f*(w.u[a+1] - w.u[a]);
    }
}

bool Planner::optimize(const Pose& x, const Rate& v, double t_measured, Trajectory& out, int iterations) {
    int elapsed = started_ ? int(std::lround((t_measured - solved_)/Trajectory::DT)) : -1;
    if (elapsed > mpc_.length() - 12) elapsed = -1;  // The old solution is used up.
    mpc_.solve(x, v, path_, load_, elapsed, elapsed < 0 ? FIRST_ITERATIONS : iterations);
    mpc_.write(t_measured, out);
    solved_ = t_measured;
    started_ = true;
    return mpc_.flown() == mpc_.length();
}
}  // namespace codemimic::online
#endif
