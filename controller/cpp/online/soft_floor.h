#pragma once

#include <Eigen/Cholesky>

#include "rne.h"
#include "soles.h"

namespace codemimic::online::detail {
// The floor contact that the derivatives of the planner use: MuJoCo's soft constraint with an elliptic friction cone at both
// ends of the seven sole capsules. A loaded sole hardly moves under it. (The small simulator has a viscous floor instead;
// it is good enough to roll out, but its derivative lets loaded soles creep and cost half of the successful runs.)
class SoftFloor {
public:
    // Finds a with M a + bias = force + J'f(a) for the pose whose links have these frames about the root, root at height.
    // a holds a first guess. Without contacts one step gives free fall. Returns after the residual is small or ROUNDS Newton steps.
    void solve(const Rne& rne, const M3& left, const V3& left_at, const M3& right, const V3& right_at, double height,
               const Vec<30>& v, const Mat<30,30>& M, const Vec<30>& force, Vec<30>& a) {
        count_ = 0;
        find(rne, 7, left, left_at, height, v);
        find(rne, 13, right, right_at, height, v);
        double cost = evaluate(rne, M, force, a);
        for (int round = 0; round < ROUNDS; ++round) {
            Mat<30,30> h = M;
            Vec<30> slope = M*a - force;
            for (int i = 0; i < count_; ++i) {
                const Point& c = points_[i];
                if (!c.active) continue;
                const auto& cols = rne.columns[c.body];
                const Mat<3,12> hj = c.H*c.J;
                for (int k = 0; k < 12; ++k) {
                    slope[cols[k]] -= c.J.col(k).dot(c.f);
                    for (int l = 0; l < 12; ++l) h(cols[k],cols[l]) += c.J.col(k).dot(hj.col(l));
                }
            }
            if (slope.squaredNorm() < 1e-8) break;
            const Vec<30> step = h.llt().solve(slope);
            double scale = 1;
            const Vec<30> from = a;
            for (int cut = 0; cut < 6; ++cut, scale *= 0.4) {
                a = from - scale*step;
                const double next = evaluate(rne, M, force, a);
                if (next <= cost) { cost = next; break; }
            }
        }
    }

    // Adds the contact to M and to the derivative rhs of the forces by pose (0-29) and rate (30-59); contacts stay as they are.
    void differentiate(const Rne& rne, const Vec<30>& v, const Vec<30>& a, Mat<30,30>& M, Mat<30,60>& rhs) const {
        for (int n = 0; n < count_; ++n) {
            const Point& c = points_[n];
            if (!c.active) continue;
            const auto& cols = rne.columns[c.body];
            const Mat<3,12> hj = c.H*c.J;
            const V3 stiff = c.H.col(0)*(K*(c.imp + c.slope*c.depth)) - c.f*(c.slope/(c.imp*(1 - c.imp)));
            for (int k = 0; k < 12; ++k) {
                const double s = c.J.col(k).dot(stiff);
                for (int l = 0; l < 12; ++l) {
                    const double d = c.J.col(k).dot(hj.col(l));
                    M(cols[k],cols[l]) += d;
                    rhs(cols[k],30 + cols[l]) -= B*d;
                    rhs(cols[k],cols[l]) -= s*c.J(0,l);
                }
            }
            // The contact point moves with the pose, and with it J'f and J'a.
            const V3 push = world(c.f);
            V3 point[12];
            for (int k = 0; k < 12; ++k) point[k] = world(c.J.col(k));
            for (int l = 2; l < 12; ++l) {
                const int j = cols[l];
                V3 dp = point[l];
                dp[2] *= 0.5;
                V3 change = V3::Zero();
                for (int k = 3; k < 12; ++k) {
                    const int i = cols[k];
                    const V3& wi = rne.screw[i].w;
                    V3 dc = wi.cross(dp);
                    if (j >= 3 && (l < k || (i < 6 && j < 6))) dc += rne.screw[j].w.cross(point[k]) - wi.cross(point[l]);
                    rhs(i,j) += dc.dot(push);
                    change += dc*(a[i] + B*v[i]);
                }
                const V3 w(change[2], change[0], change[1]);
                for (int k = 0; k < 12; ++k) rhs(cols[k],j) -= hj.col(k).dot(w);
            }
        }
    }

private:
    static constexpr int ROUNDS = 8;
    static constexpr double RADIUS = 0.01, FRICTION = 0.6;
    static constexpr double SETTLE = 0.02, IMP_LOW = 0.9, IMP_HIGH = 0.95, WIDTH = 0.001;  // solref, solimp of the model
    static constexpr double K = 1/(IMP_HIGH*IMP_HIGH*SETTLE*SETTLE), B = 2/(IMP_HIGH*SETTLE);
    static constexpr double FOOT_INVWEIGHT = 0.5908;  // 1/kg, mobility of the foot in the zero pose (MuJoCo body_invweight0)

    // Directions of rows: normal, x, y.
    struct Point {
        int body;
        double depth, imp, slope, D;  // depth < 0; impedance and its derivative by depth; 1/regularization
        Mat<3,12> J;
        V3 aref, f;
        Mat<3,3> H;
        bool active;
    };
    static V3 world(const V3& r) { return {r[1], r[2], r[0]}; }

    void find(const Rne& rne, int body, const M3& r, const V3& at, double height, const Vec<30>& v) {
        constexpr double SIDES[7][3] = {{0.075, -0.025, 0.025}, {0.0425, -0.02, 0.0725}, {0.041, -0.01, 0.079}, {0.0415, 0, 0.0815},
                                        {0.041, 0.01, 0.079}, {0.0425, 0.02, 0.0725}, {0.075, 0.025, 0.025}};
        for (const auto& s : SIDES) for (double end : {-s[2], s[2]}) {
            V3 p = at + r*V3(s[0] + end, s[1], -0.045);
            const double depth = height + p[2] - RADIUS;
            if (depth >= 0) continue;
            Point& c = points_[count_++];
            c.body = body;
            c.depth = depth;
            p[2] -= RADIUS + 0.5*depth;
            const double x = std::min(-depth/WIDTH, 1.0);
            const double y = x < 0.5 ? 2*x*x : 1 - 2*(1-x)*(1-x), dy = x >= 1 ? 0 : x < 0.5 ? 4*x : 4*(1-x);
            c.imp = IMP_LOW + y*(IMP_HIGH - IMP_LOW);
            c.slope = -dy*(IMP_HIGH - IMP_LOW)/WIDTH;
            c.D = c.imp/((1 - c.imp)*FOOT_INVWEIGHT);
            V3 speed = V3::Zero();
            for (int k = 0; k < 12; ++k) {
                const auto& screw = rne.screw[rne.columns[body][k]];
                const V3 d = screw.v + screw.w.cross(p);
                c.J.col(k) = V3(d[2], d[0], d[1]);
                speed += c.J.col(k)*v[rne.columns[body][k]];
            }
            c.aref = -B*speed;
            c.aref[0] -= K*c.imp*depth;
        }
    }

    // Forces and curvature of all contacts at a; returns the cost that the true acceleration minimizes.
    double evaluate(const Rne& rne, const Mat<30,30>& M, const Vec<30>& force, const Vec<30>& a) {
        double cost = 0.5*a.dot(M*a) - a.dot(force);
        for (int i = 0; i < count_; ++i) {
            Point& c = points_[i];
            V3 e = -c.aref;
            for (int k = 0; k < 12; ++k) e += c.J.col(k)*a[rne.columns[c.body][k]];
            const V2 u = FRICTION*e.tail<2>();
            const double n = FRICTION*e[0], t = u.norm();
            c.active = !(n >= FRICTION*t);
            if (!c.active) {
                c.f.setZero();
            } else if (FRICTION*n + t <= 0) {  // sticks
                c.f = -c.D*e;
                c.H = c.D*Mat<3,3>::Identity();
                cost += 0.5*c.D*e.squaredNorm();
            } else {  // slides
                const double d = c.D/(FRICTION*FRICTION*(1 + FRICTION*FRICTION)), over = n - FRICTION*t;
                const V2 way = u/t;
                c.f[0] = -d*over*FRICTION;
                c.f.tail<2>() = -c.f[0]*FRICTION*way;
                const double both = d*FRICTION*FRICTION;
                c.H(0,0) = both;
                c.H.block<2,1>(1,0) = -both*FRICTION*way;
                c.H.block<1,2>(0,1) = c.H.block<2,1>(1,0).transpose();
                const Mat<2,2> along = way*way.transpose();
                c.H.block<2,2>(1,1) = both*FRICTION*FRICTION*along
                    - d*over*FRICTION*FRICTION*FRICTION/t*(Mat<2,2>::Identity() - along);
                cost += 0.5*d*over*over;
            }
        }
        return cost;
    }

    Point points_[28];
    int count_ = 0;
};
}  // namespace codemimic::online::detail
