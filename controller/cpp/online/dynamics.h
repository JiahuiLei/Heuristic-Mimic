#pragma once

#ifdef CODEMIMIC_PORTABLE
#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <vector>
#include <Eigen/Core>
#include <Eigen/Geometry>
namespace codemimic {
template<int N> using Vec = Eigen::Matrix<double,N,1>;
template<int R,int C> using Mat = Eigen::Matrix<double,R,C,Eigen::RowMajor>;
using V2=Vec<2>;
using V3=Vec<3>;
using Pose=Vec<31>;
using Joints=Vec<24>;
using Error=Vec<60>;
}
#else
#include "../core.h"
#endif

namespace codemimic::online {
using Velocity = Vec<30>;
using Gain = Mat<24,60>;

struct Mechanics {
    Mat<30,30> M;
    Velocity bias;  // M*a + bias = tau + J^T*f; gravity + Coriolis, no friction
    Mat<12,30> J;  // left xyz, left angular, right xyz, right angular (world frame)
    Vec<12> Jdot_v;
    Mat<2,3> feet;  // left/right foot site positions
    V3 com, com_velocity, angular_momentum;
    std::array<Mat<3,3>,2> foot_rotation;
};

// Tangent order: root xyz, local rotation vector, joints, then 30 velocities.
// The free joint uses world linear and root-local angular velocity, as in MuJoCo.
struct Linearization {
    Mat<60,60> A;
    Mat<60,24> B;
    Mat<6,30> J;  // world linear velocity Jacobians of left/right foot sites
};

class MiniDynamics {
public:
    explicit MiniDynamics(double timestep=.002);
    ~MiniDynamics();
    MiniDynamics(const MiniDynamics&) = delete;
    MiniDynamics& operator=(const MiniDynamics&) = delete;
    void mechanics(const Pose& q, const Velocity& v, Mechanics& out);
    void linearize(const Pose& q, const Velocity& v, const Joints& u,
                   const Joints& kp, const Joints& kd, Linearization& out, int substeps=1);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#ifdef CODEMIMIC_PORTABLE
using Dynamics = MiniDynamics;
#else
// One instance per worker. The supplied nominal R1 model is borrowed, never modified.
// Use the 2 ms model for comparison. Inputs u are nominal joint torques (Nm).
class Dynamics {
public:
    explicit Dynamics(const mjModel* model);
    ~Dynamics();
    Dynamics(const Dynamics&) = delete;
    Dynamics& operator=(const Dynamics&) = delete;

    void mechanics(const Pose& q, const Velocity& v, Mechanics& out);

    // Linearize one model timestep. Gains are derivatives of applied motor torque
    // wrt deviations about (q,v); use zero kp,kd to obtain open-loop A and B.
    // With 2,4,8,... substeps compose the frozen local PD model for the whole knot.
    void linearize(const Pose& q, const Velocity& v, const Joints& u,
                   const Joints& kp, const Joints& kd, Linearization& out, int substeps=1);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
#endif
}  // namespace codemimic::online
