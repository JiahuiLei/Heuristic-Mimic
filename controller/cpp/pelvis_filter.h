#pragma once
// Pelvis attitude, velocity and height from the packets the R1 sends. C++17, Eigen headers only, no allocation, no plan input.
// The same filter in Python: src/codemimic/pelvis_filter.py; tests/test_pelvis_filter.py holds the two together.
#include <algorithm>
#include <cmath>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/LU>

namespace codemimic {
struct Packet { double q[24], dq[24], tau[24], gyro[3], accel[3], quat[4]; };  // LowState in joint order, quaternion wxyz

struct PelvisState {
    double quat[4];      // wxyz, tilt offset of the IMU removed
    double velocity[3];  // of the pelvis origin, world axes: qvel[:3]
    double height;       // of the pelvis origin above the lowest sole
    double contact[2];   // left, right, 0 to 1
    double accel[3];     // of the IMU, world axes, gravity removed
};

// Origin, given as [..] beside each number:
// [noise]  half width / sqrt(3) of the uniform sensor noise in world.py's condition 'real'.
// [search] evolution search from random draws over at least 1.5 decades per constant; the former values were neither a start nor known
//          to it. 82 recordings, half of the seeds to choose, half to check, against the simulator's true state: the live solver
//          (6289eca) and policies/mimic_search driving on that true state, fourteen motion windows, standing and shoves. No network drove.
// [draw]   best of 60 random pairs on the same choosing seeds and 12 recordings with velocity jumps ('push').
struct PelvisTuning {
    double gyro = .11547;        // rad/s, one reading [noise]
    double tilt = .011547;       // rad, one reading [noise]
    double encoder = .00314;     // rad, one reading [search]
    double rate = .207;          // rad/s, one joint velocity reading [search]
    double accel = .267;         // m/s^2, one reading [search]
    double alias = 48.5;         // 1/s, share of a jump between two packets that the trapezoid may miss, per packet interval [search]
    double tilt_bias = .011547;  // rad, constant [noise]
    double slip = .0374;         // m/s, of a loaded sole [search]
    double lost = .11;           // m/s, added as the load vanishes [search]
    double friction = 1.59;      // m/s at a tangential force equal to the normal force; grows with the square [search]
    double slip_gain = 1.8;      // weight of a sole that keeps moving against the prediction [search]
    double slip_s = .0129;       // s, over which that motion is averaged [search]
    double slip_gate = 2.85;     // standard deviations of it that are not slip [search]
    double doubt = .198;         // m/s: when all loaded soles contradict the velocity by more, [draw]
    double patience = 1.15;      // s: for longer than this, they are right [draw]
    double slip_memory = .00234; // s, slip as wander of the anchor [search]
    double slip_white = 2.28;    // share of slip in the velocity reading [search]
    double load = 51.2;          // N, where a foot begins to count [search]
    double load_width = 16.5;    // N [search]
    double height_s = .0292;     // s, over which the height settles on the lowest loaded sole [search]
    double floor_s = .785;       // s, over which the soles' common floor corrects the vertical velocity [search]
    double lever_s = .0031;      // s, smoothing of the IMU's turn about the pelvis origin [search]
};

class PelvisFilter {
public:
    explicit PelvisFilter(const PelvisTuning &tuning = {}) : k(tuning) {}
    void reset(const Packet &s);
    // Every packet once, dt since the one before. dt = .002 is what the robot sends; .004 works with more error.
    const PelvisState &update(const Packet &s, double dt);
    const PelvisState &state() const { return out; }

private:
    using V2 = Eigen::Vector2d;
    using V3 = Eigen::Vector3d;
    using V6 = Eigen::Matrix<double,6,1>;
    using M3 = Eigen::Matrix3d;
    using M36 = Eigen::Matrix<double,3,6>;
    using M6 = Eigen::Matrix<double,6,6>;
    // Errors: attitude (world), IMU velocity, tilt offset (body x, y), contact point left and right minus IMU.
    static constexpr int N = 14, TH = 0, VEL = 3, TILT = 6, FOOT = 8;
    using Row = Eigen::Matrix<double,3,N>;
    struct Joint { double pos[3], quat[4], axis[3], com[3], mass; };
    struct Robot { Joint leg[2][6]; double sole[2][3], imu[3]; };
    static const Robot &robot() {
        static constexpr Robot r = {
#include "pelvis_robot.inl"
        };
        return r;
    }
    struct Leg { V3 origin[6], axis[6], site; M3 rotation; };
    struct Load { double normal, ratio; V2 pressure; };

    static V3 vec(const double *p) { return Eigen::Map<const V3>(p); }
    static M3 skew(const V3 &a) { return (M3() << 0, -a[2], a[1], a[2], 0, -a[0], -a[1], a[0], 0).finished(); }
    static Eigen::Vector4d product(const Eigen::Vector4d &a, const Eigen::Vector4d &b) {
        return {a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3], a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2],
                a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1], a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0]};
    }
    static Eigen::Vector4d turn(const V3 &w) {
        const double a = w.norm();
        const V3 v = (a < 1e-9 ? .5 : std::sin(.5*a)/a) * w;
        return {std::cos(.5*a), v[0], v[1], v[2]};
    }
    static M3 matrix(const Eigen::Vector4d &q) {
        const double w = q[0], x = q[1], y = q[2], z = q[3];
        return (M3() << 1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)).finished();
    }
    Leg kinematics(int side, const double *q, V6 &torque, const double *tau, const V3 &force) const;
    Load load(const Leg &leg, const M36 &J, const V6 &torque) const;
    void correct(const Row &H, const V3 &residual, const M3 &noise);

    PelvisTuning k;
    PelvisState out{};
    Eigen::Matrix<double,N,N> P;
    Eigen::Vector4d quat;
    M3 R;
    V3 v, acc, gyro, lever, foot[2], drift[2];
    V2 tilt, pressure[2];
    double contradicted = 0, climb = 0;
    bool active = false;
};

inline void PelvisFilter::reset(const Packet &s) {
    quat = Eigen::Map<const Eigen::Vector4d>(s.quat).normalized();
    R = matrix(quat);
    P.setZero();
    P.diagonal() << V3::Constant(4e-4), V3::Constant(.09), V2::Constant(k.tilt_bias*k.tilt_bias), V6::Ones();
    v.setZero(); acc.setZero(); tilt.setZero();
    for (int i=0; i<2; ++i) { foot[i].setZero(); drift[i].setZero(); pressure[i].setZero(); }
    gyro = lever = vec(s.gyro);
    contradicted = climb = 0;
    active = false;
}

inline void PelvisFilter::correct(const Row &H, const V3 &residual, const M3 &noise) {
    const Eigen::Matrix<double,N,3> PH = P * H.transpose();
    const Eigen::Matrix<double,N,3> K = PH * (H*PH + noise).inverse();
    const Eigen::Matrix<double,N,1> x = K * residual;
    P -= K * PH.transpose();
    P = (.5 * (P + P.transpose())).eval();
    quat = product(turn(x.segment<3>(TH)), quat).normalized();
    R = matrix(quat);
    v += x.segment<3>(VEL);
    tilt += x.segment<2>(TILT);
    for (int i=0; i<2; ++i) foot[i] += x.segment<3>(FOOT+3*i);
}

// Leg in pelvis axes from the pelvis origin; torque = what gravity and the pelvis acceleration ask for, minus the measured one.
inline PelvisFilter::Leg PelvisFilter::kinematics(int side, const double *q, V6 &torque, const double *tau, const V3 &force) const {
    Leg leg;
    V3 at = V3::Zero(), com[6];
    M3 r = M3::Identity();
    for (int j=0; j<6; ++j) {
        const Joint &b = robot().leg[side][j];
        at += r*vec(b.pos);
        r = r*matrix(Eigen::Map<const Eigen::Vector4d>(b.quat));
        leg.origin[j] = at;
        leg.axis[j] = r*vec(b.axis);
        r = r*matrix(turn(q[j]*vec(b.axis)));
        com[j] = at + r*vec(b.com);
    }
    leg.rotation = r;
    leg.site = at + r*vec(robot().sole[side]);
    V3 moment = V3::Zero();
    double mass = 0;
    for (int j=5; j>=0; --j) {
        const double m = robot().leg[side][j].mass;
        moment += m*com[j];
        mass += m;
        torque[j] = leg.axis[j].dot((moment - mass*leg.origin[j]).cross(force)) - tau[j];
    }
    return leg;
}

// Floor wrench on the sole from the joint torques, J^T w = torque, with a prior for the directions they hardly feel.
inline PelvisFilter::Load PelvisFilter::load(const Leg &leg, const M36 &J, const V6 &torque) const {
    M6 T;
    T.topRows<3>() = leg.rotation.transpose()*J;
    for (int j=0; j<6; ++j) T.col(j).tail<3>() = leg.rotation.transpose()*leg.axis[j];
    const V6 prior = (V6() << 80.*80., 80.*80., 300.*300., 12.*12., 12.*12., 3.*3.).finished();
    M6 A = T.transpose()*prior.asDiagonal()*T;
    A.diagonal().array() += 1.;
    const V6 w = prior.asDiagonal()*(T*A.ldlt().solve(torque));
    const V3 F = R*(leg.rotation*w.head<3>());
    const double normal = std::max(w[2], 60.);
    return {F[2], std::min(1., std::hypot(F[0], F[1])/std::max(F[2], 60.)),
            V2(std::clamp(-w[4]/normal, -.0815, .0815), std::clamp(w[3]/normal, -.035, .035))};
}

inline const PelvisState &PelvisFilter::update(const Packet &s, double dt) {
    const V3 w = vec(s.gyro), force = vec(s.accel), imu = vec(robot().imu);
    if (active) {
        quat = product(quat, turn(.5*dt*(w+gyro))).normalized();
        R = matrix(quat);
        const V3 felt = R*force, a = felt - V3(0,0,9.81), dv = .5*dt*(a+acc);
        const M3 G = -dt*skew(felt);
        P.middleRows<3>(VEL) += G*P.middleRows<3>(TH);
        for (int i=0; i<2; ++i) P.middleRows<3>(FOOT+3*i) -= dt*P.middleRows<3>(VEL);
        P.middleCols<3>(VEL) += P.middleCols<3>(TH)*G.transpose();
        for (int i=0; i<2; ++i) P.middleCols<3>(FOOT+3*i) -= dt*P.middleCols<3>(VEL);
        for (int i=0; i<2; ++i) foot[i] -= dt*(v+.5*dv);
        v += dv;
        const V3 jump = k.alias*dt*(a-acc);
        P.diagonal().segment<3>(TH).array() += dt*dt*k.gyro*k.gyro;
        P.diagonal().segment<3>(VEL).array() += dt*dt*(k.accel*k.accel + jump.array().square());
        acc = a;
        lever += (1-std::exp(-dt/k.lever_s))*(w-lever);
    } else {
        acc = R*force - V3(0,0,9.81);
    }
    gyro = w;
    {   // The attitude the IMU reports is ours turned by its tilt offset.
        const Eigen::Vector4d mine = product(quat, turn(V3(tilt[0], tilt[1], 0)));
        Eigen::Vector4d e = product(Eigen::Map<const Eigen::Vector4d>(s.quat).normalized(), Eigen::Vector4d(mine[0], -mine[1], -mine[2], -mine[3]));
        if (e[0] < 0) e = -e;
        const double n = e.tail<3>().norm();
        Row H = Row::Zero();
        H.block<3,3>(0,TH).setIdentity();
        H.block<3,2>(0,TILT) = R.leftCols<2>();
        correct(H, (n < 1e-12 ? 2. : 2*std::atan2(n, e[0])/n)*e.tail<3>(), M3::Identity()*k.tilt*k.tilt);
    }
    // A sole slides for a moment. When every loaded sole keeps moving against the prediction, the velocity is wrong.
    double least = 1e9;
    for (int i=0; i<2; ++i) if (active && out.contact[i] > .5) least = std::min(least, std::hypot(drift[i][0], drift[i][1]));
    if (least < 1e9) contradicted = std::max(0., contradicted + (least > k.doubt ? dt : -dt));
    if (contradicted > k.patience && least < 1e9) P.diagonal().segment<2>(VEL).array() += least*least*dt/k.slip_s;
    double lowest = 1e9;
    for (int i=0; i<2; ++i) {
        V6 torque;
        const Leg leg = kinematics(i, s.q+6*i, torque, s.tau+6*i, force);
        M36 J;
        for (int j=0; j<6; ++j) J.col(j) = leg.axis[j].cross(leg.site-leg.origin[j]);
        const Load f = load(leg, J, torque);
        const M3 sole = R*leg.rotation;
        lowest = std::min(lowest, (R*leg.site)[2] - .0815*std::abs(sole(2,0)) - .025*std::abs(sole(2,1)));
        const double c = 1/(1+std::exp((k.load-f.normal)/k.load_width));
        out.contact[i] = c;
        // The point of the sole under the pressure stands still; when the pressure moves, the anchor moves with it.
        if (active) foot[i] += sole.leftCols<2>()*(f.pressure-pressure[i]);
        pressure[i] = f.pressure;
        const V3 point = leg.site + leg.rotation.leftCols<2>()*f.pressure, arm = R*(point-imu);
        const int at = FOOT+3*i;
        if (!active || c < .02) {
            foot[i] = arm;
            drift[i].setZero();
            P.middleRows<3>(at).setZero();
            P.middleCols<3>(at).setZero();
            P.diagonal().segment<3>(at).setOnes();
            if (c < .02) continue;
        }
        for (int j=0; j<6; ++j) J.col(j) = R*leg.axis[j].cross(point-leg.origin[j]);
        const V3 moving = (R*w).cross(arm) + J*Eigen::Map<const V6>(s.dq+6*i), residual = -(v+moving);
        const M3 JJ = J*J.transpose(), A = skew(arm);
        const M3 reading = k.rate*k.rate*JJ - k.gyro*k.gyro*A*A;
        const double pass = 1-std::exp(-dt/k.slip_s);
        drift[i] += pass*(residual-drift[i]);
        const double sigma = std::sqrt(P(VEL,VEL) + P(VEL+1,VEL+1) + .5*pass*(reading(0,0)+reading(1,1)));
        const double moved = k.slip_gain*std::max(0., std::hypot(drift[i][0], drift[i][1]) - k.slip_gate*sigma);
        const double still = k.slip + k.lost*(1-c)/(c+1e-3), creep = k.friction*f.ratio*f.ratio;
        const double slip = still*still + moved*moved + creep*creep;
        P.diagonal().segment<3>(at).array() += slip*dt*k.slip_memory;
        Row H = Row::Zero();
        H.block<3,3>(0,TH) = A;
        H.block<3,3>(0,at).setIdentity();
        correct(H, arm-foot[i], k.encoder*k.encoder*JJ + 1e-6*M3::Identity());
        H.setZero();
        H.block<3,3>(0,TH) = -skew(moving);
        H.block<3,3>(0,VEL).setIdentity();
        correct(H, -(v+moving), reading + slip*k.slip_white*.004/dt*M3::Identity());
    }
    V3 pelvis = v - R*lever.cross(imu);
    pelvis[2] -= climb;
    if (!active) out.height = -lowest;
    else {
        // Every sole sinks at landing and rises while loaded, so the anchors climb; all of them stand on one floor.
        const double gap = std::max(out.contact[0], out.contact[1])*(out.height+dt*pelvis[2]+lowest);
        out.height += dt*pelvis[2] - (1-std::exp(-dt/k.height_s))*gap;
        climb += dt/(k.height_s*k.floor_s)*gap;
    }
    Eigen::Map<Eigen::Vector4d>(out.quat) = quat;
    Eigen::Map<V3>(out.velocity) = pelvis;
    Eigen::Map<V3>(out.accel) = acc;
    active = true;
    return out;
}
}  // namespace codemimic
