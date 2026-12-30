#include "controller.h"
#include "soles.h"

namespace codemimic::online {
namespace {
constexpr double POSITION_RATE = 0.5, VELOCITY_RATE = 0.25;  // share of a new joint or gyro deviation taken per tick
constexpr double EFFORT = 0.78;    // cap of the whole motor demand; motors can be 15 % stronger than their name plate
constexpr double DEPTH_M = 0.0025, DEPTH_RATE = 0.3, NEAR_M = 0.02;  // sole depth under the weight; larger gaps are real
constexpr double PD_SHARE = 0.3;   // of the torque sent as a shift of the joint target

Quat conjugate_product(const Quat& a, const Quat& b) {  // conj(a) * b
    return {a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3], a[0]*b[1] - a[1]*b[0] - a[2]*b[3] + a[3]*b[2],
            a[0]*b[2] + a[1]*b[3] - a[2]*b[0] - a[3]*b[1], a[0]*b[3] - a[1]*b[2] + a[2]*b[1] - a[3]*b[0]};
}
Quat times(const Quat& a, const Quat& b) { return conjugate_product({a[0], -a[1], -a[2], -a[3]}, b); }

V3 rotation_vector(const Quat& q) {
    const V3 axis = q.tail<3>();
    const double s = axis.norm();
    if (s < 1e-12) return V3::Zero();
    double angle = 2*std::atan2(s, q[0]);
    if (angle > M_PI) angle -= 2*M_PI;
    return axis*(angle/s);
}
Quat quaternion(const V3& r) {
    const double angle = r.norm();
    if (angle < 1e-12) return {1, 0, 0, 0};
    const V3 axis = r*(std::sin(angle/2)/angle);
    return {std::cos(angle/2), axis[0], axis[1], axis[2]};
}
}  // namespace

void Tracker::reset() {
    ready_ = false;
    depth_ = 0;
    error_.setZero();
}

Tracker::Sample Tracker::at(double time) const {
    const double k = std::clamp((time - plan_.time)/Trajectory::DT, 0.0, double(Trajectory::STEPS - 1));
    const int i = std::min(int(k), Trajectory::STEPS - 2);
    const double f = k - i;
    Sample s;
    s.x = plan_.x[i] + f*(plan_.x[i+1] - plan_.x[i]);
    s.x.segment<4>(3).normalize();
    s.v = plan_.v[i] + f*(plan_.v[i+1] - plan_.v[i]);
    s.u = plan_.u[i] + f*(plan_.u[i+1] - plan_.u[i]);
    s.knot = Trajectory::KNOTS - 1;
    while (s.knot > 0 && plan_.starts[s.knot] > i) --s.knot;
    return s;
}

// Tangent order: xyz, local rotation vector, joints, then 30 velocities. The horizontal position is free.
Error Tracker::difference(const Sample& plan, const Pose& x, const Vec<30>& v) {
    Error e;
    e << 0, 0, x[2] - plan.x[2], rotation_vector(conjugate_product(plan.x.segment<4>(3), x.segment<4>(3))),
         x.tail<24>() - plan.x.tail<24>(), v - plan.v;
    return e;
}

void Tracker::use(const Trajectory& next) {
    plan_ = next;
    error_ = difference(at(time_), ready_ ? pose_ : measured_, ready_ ? rate_ : measured_rate_);
    ready_ = true;
}

void Tracker::observe(const Pose& x, const Vec<30>& v, double time) {
    measured_ = x;
    const M3 root = matrix(x.segment<4>(3));
    const V2 share = load();
    double total = 0, gap = 0;
    for (int leg = 0; leg < 2; ++leg) {
        Leg foot;
        leg_chain(leg, root, x.data() + 7 + 6*leg, foot);
        const double off = -DEPTH_M - (x[2] + lowest(foot));
        const double w = std::abs(off) < NEAR_M ? std::clamp(share[leg]/0.4, 0.0, 1.0) : 0.0;
        total += w;
        gap += w*off;
    }
    if (total > 0.3) depth_ += DEPTH_RATE*(gap/total - depth_);
    measured_[2] += depth_;
    pose_ = measured_;
    measured_rate_ = rate_ = v;
    time_ = time;
    if (!ready_) return;
    const Sample plan = at(time);
    Error change = difference(plan, measured_, v) - error_;
    change.segment<24>(6) *= POSITION_RATE;
    change.tail<27>() *= VELOCITY_RATE;
    error_ += change;
    pose_[2] = plan.x[2] + error_[2];
    pose_.segment<4>(3) = times(plan.x.segment<4>(3), quaternion(error_.segment<3>(3)));
    pose_.tail<24>() = plan.x.tail<24>() + error_.segment<24>(6);
    rate_ = plan.v + error_.tail<30>();
}

MotorTargets Tracker::command(double delay) const {
    const Sample plan = at(time_ + delay);
    const Joints q = plan.x.tail<24>(), dq = plan.v.tail<24>();
    // What the motor will add when this command acts: the joint is then where the plan is, plus today's deviation.
    const Joints pd = -lim_.kp.cwiseProduct(error_.segment<24>(6)) - lim_.kd.cwiseProduct(error_.tail<24>());
    const Joints limit = EFFORT*lim_.effort;
    const Joints tau = (plan.u - plan_.gains[plan.knot]*error_ + pd).cwiseMax(-limit).cwiseMin(limit) - pd;
    MotorTargets out;
    out.q = (q + PD_SHARE*tau.cwiseQuotient(lim_.kp)).cwiseMax(lim_.lower).cwiseMin(lim_.upper);
    out.dq = dq;
    out.tau = tau - lim_.kp.cwiseProduct(out.q - q);
    out.kp = lim_.kp;
    out.kd = lim_.kd;
    // The largest measured shoulder overshoot was .124 rad. Keep the arms and waist
    // inside that reserve and fade only the outward drive, retaining motor damping.
    for (int j = 12; j < 24; ++j) {
        const double lo = lim_.lower[j] + .13, hi = lim_.upper[j] - .13;
        out.q[j] = std::clamp(out.q[j], lo, hi);
        const double p = pose_[7+j] + delay*rate_[6+j];
        for (double sign : {-1., 1.}) {
            const double gap = sign*((sign > 0 ? hi : lo) - p);
            if (gap >= 0) continue;
            const double brake = std::min(-gap/.055, 1.);
            if (sign*out.dq[j] > 0) out.dq[j] *= 1-brake;
            if (sign*out.tau[j] > 0) out.tau[j] *= 1-brake;
        }
    }
    return out;
}

V2 Tracker::load() const {
    if (!ready_) return V2(0.5, 0.5);
    return plan_.load[std::clamp(int((time_ - plan_.time)/Trajectory::DT), 0, Trajectory::STEPS - 1)];
}
}  // namespace codemimic::online
