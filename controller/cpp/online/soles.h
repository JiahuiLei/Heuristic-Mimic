#pragma once

#include <Eigen/Geometry>

#include "../minisim/r1.hpp"
#include "dynamics.h"

namespace codemimic::online {
using M3 = Mat<3,3>;
using Quat = Vec<4>;  // wxyz

inline M3 matrix(const Quat& q) { return Eigen::Quaterniond(q[0], q[1], q[2], q[3]).toRotationMatrix(); }

inline const V3 SITE(0.04, 0, -0.055);  // middle of the sole in the foot frame
inline constexpr int LEG_AXES[6] = {1, 0, 2, 1, 1, 0};
// Sole capsules in the foot frame: forward place, sideways place, half length. Radius 10 mm, axis 45 mm below the ankle.
inline constexpr double CAPSULES[4][3] = {{0.075, 0.025, 0.025}, {0.0425, 0.020, 0.0725}, {0.041, 0.010, 0.079}, {0.0415, 0, 0.0815}};

struct Foot { M3 r; V3 sole; };  // sole in the frame of the root position, world axes
struct Leg : Foot { V3 at[6], axis[6]; };

inline void leg_chain(int side, const M3& root, const double* q, Leg& out) {
    M3 r = root;
    V3 p = V3::Zero();
    for (int j = 0; j < 6; ++j) {
        const auto& l = minisim::detail::links[1 + 6*side + j];
        p += r*V3(l.r[0], l.r[1], l.r[2]);
        if (l.sine != 0) {
            const V3 y = r.col(1), z = r.col(2);
            r.col(1) = l.cosine*y + l.sine*z;
            r.col(2) = l.cosine*z - l.sine*y;
        }
        const int a = LEG_AXES[j], b = (a+1)%3, c = (a+2)%3;
        out.at[j] = p;
        out.axis[j] = r.col(a);
        const double co = std::cos(q[j]), si = std::sin(q[j]);
        const V3 u = r.col(b), w = r.col(c);
        r.col(b) = co*u + si*w;
        r.col(c) = co*w - si*u;
    }
    out.r = r;
    out.sole = p + r*SITE;
}

inline double lowest(const Foot& f) {
    double low = 1e9;
    for (const auto& c : CAPSULES) for (double side : {-c[1], c[1]})
        low = std::min(low, (f.sole + f.r*(V3(c[0], side, -0.045) - SITE))[2] - 0.01 - c[2]*std::abs(f.r(2,0)));
    return low;
}
}  // namespace codemimic::online
