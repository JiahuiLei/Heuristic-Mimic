#include "window_reference.h"

#include <Eigen/Cholesky>

#include <cmath>

#include "arm_clearance.h"
#include "filters.h"
#include "soles.h"


namespace codemimic::online {
namespace {
constexpr double DT = WindowReference::DT, GRAVITY = 9.81;
constexpr double CONTACT_M = 0.03, CONTACT_SPEED = 0.9;       // a sole corner below and slower than this can carry load
constexpr double MU = 0.5, LEAN = 0.42;                       // friction of the rays; largest horizontal over vertical force
constexpr double FLOAT_M = 0.06, FLAT_RAD = 0.2, RAISED_M = 0.03, LEG_M = 0.575;
constexpr double LEG_WEIGHT = 2, PLACE_WEIGHT = 0.3, HEIGHT_WEIGHT = 30, END_WEIGHT = 1, REACH_WEIGHT = 100, LEAN_WEIGHT = 60;
constexpr double FIXED = 1e3, RETURN_S = 3, INNER_SOLE = 0.6, EFFORT = 0.8;
constexpr int FIRST_CLEARING = 10, CLEARING = 2;  // passes per window
constexpr double KEEP = 0.97, FADE = 0.95;         // of the arms' shift: from window to window, from the last known knot on
constexpr int PASSES = 3, LIMIT_ROUNDS = 8, IK_ROUNDS = 8;
const V3 HIP[2] = {{0.028, 0.082, -0.09}, {0.028, -0.082, -0.09}};

template<class T> void smooth(std::vector<T>& a, double seconds) { smooth_samples(a, seconds/DT); }

void interpolate(std::vector<double>& a, const std::vector<char>& good) {  // np.interp over the good places
    int last = -1;
    const int n = a.size();
    for (int i = 0; i <= n; ++i) {
        if (i < n && !good[i]) continue;
        for (int k = last + 1; k < i; ++k)
            a[k] = last < 0 ? (i < n ? a[i] : 0) : i == n ? a[last] : a[last] + (a[i] - a[last])*(k - last)/(i - last);
        last = i;
    }
}

// min |A x - b|^2, x >= 0 by its normal matrix (Lawson-Hanson).
template<int N> struct NonNegative {
    Mat<N,N> h;
    Vec<N> c, x;
    int n = 0;
    void solve() {
        std::array<char,N> in{};
        for (int i = 0; i < n; ++i) x[i] = 0;
        for (int round = 0; round < 3*n; ++round) {
            int best = -1;
            double top = 1e-9*(1 + c.head(n).cwiseAbs().maxCoeff());
            for (int i = 0; i < n; ++i) {
                if (in[i]) continue;
                const double g = c[i] - h.row(i).head(n).dot(x.head(n));
                if (g > top) { top = g; best = i; }
            }
            if (best < 0) return;
            in[best] = 1;
            for (;;) {
                int idx[N], k = 0;
                for (int i = 0; i < n; ++i) if (in[i]) idx[k++] = i;
                if (!k) return;
                Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,0,N,N> s(k, k);
                Eigen::Matrix<double,Eigen::Dynamic,1,0,N,1> r(k);
                for (int a = 0; a < k; ++a) {
                    r[a] = c[idx[a]];
                    for (int b = 0; b < k; ++b) s(a,b) = h(idx[a],idx[b]);
                }
                s.llt().solveInPlace(r);
                double step = 1;
                for (int a = 0; a < k; ++a)
                    if (r[a] <= 0) step = std::min(step, x[idx[a]]/std::max(x[idx[a]] - r[a], 1e-300));
                for (int a = 0; a < k; ++a) x[idx[a]] += step*(r[a] - x[idx[a]]);
                if (step >= 1) break;
                for (int a = 0; a < k; ++a) if (r[a] <= 0 && x[idx[a]] <= 1e-12) { x[idx[a]] = 0; in[idx[a]] = 0; }
            }
        }
    }
};

// Regularized contact fit: min ||G f - b||² + lambda ||f||², f >= 0.
// At the optimum f = max(G' y,0) and lambda y = b - G f. Guess all
// rays active, then solve in wrench space (six rows, at most 32 rays).
// An unchanged positive set certifies the solution. If masks cycle, use
// the original nonnegative fit rather than accepting a partial solve.
void contact_fit(const Eigen::Matrix<double,6,32>& g, const Vec<6>& b, NonNegative<32>& fit) {
    constexpr double lambda = 0.0025;
    const int n = fit.n;
    unsigned mask = ~0u >> (32-n);
    for (int round = 0; round < 10; ++round) {
        Mat<6,6> h = lambda*Mat<6,6>::Identity();
        for (int i = 0; i < n; ++i) if (mask & (1u << i)) {
            for (int j = 0; j < 6; ++j) h.col(j) += g.col(i)*g(j,i);
        }
        const Vec<6> y = h.llt().solve(b);
        unsigned next = 0;
        for (int i = 0; i < n; ++i) {
            fit.x[i] = std::max(0., g.col(i).dot(y));
            if (fit.x[i] > 0.) next |= 1u << i;
        }
        if (mask == next) return;
        mask = next;
    }
    fit.h.topLeftCorner(n,n).noalias() = g.leftCols(n).transpose()*g.leftCols(n);
    fit.h.diagonal().head(n).array() += lambda;
    fit.c.head(n).noalias() = g.leftCols(n).transpose()*b;
    fit.solve();
}

// Rows with few entries, solved as a band over the knots plus a small border of footholds. Two right sides: x and y.
struct PathProblem {
    int n = 0, m = 0;
    std::vector<V3> band;  // diagonal and two sub-diagonals of knot i: h(i,i), h(i,i-1), h(i,i-2)
    Eigen::MatrixXd border, corner, rhs, foot;
    void resize(int knots, int steps) {
        n = knots; m = steps;
        band.assign(n, V3::Zero());
        border.setZero(n, m); corner.setZero(m, m); rhs.setZero(n, 2); foot.setZero(m, 2);
    }
    struct Entry { int at; double value; };
    template<int A, int B> void add(const std::array<Entry,A>& p, const std::array<Entry,B>& s, const V2& goal) {
        for (const auto& e : p) {
            if (e.at < 0) continue;
            for (const auto& o : p) if (o.at >= 0 && o.at <= e.at) band[e.at][e.at - o.at] += e.value*o.value;
            for (const auto& o : s) if (o.at >= 0) border(e.at, o.at) += e.value*o.value;
            rhs.row(e.at) += e.value*goal.transpose();
        }
        for (const auto& e : s) {
            if (e.at < 0) continue;
            for (const auto& o : s) if (o.at >= 0) corner(e.at, o.at) += e.value*o.value;
            foot.row(e.at) += e.value*goal.transpose();
        }
    }
    void solve(Eigen::MatrixXd& p, Eigen::MatrixXd& s) {
        for (int i = 0; i < n; ++i) {  // Cholesky of the band
            V3& b = band[i];
            if (i > 1) b[2] /= band[i-2][0];
            if (i > 0) b[1] = (b[1] - (i > 1 ? b[2]*band[i-1][1] : 0))/band[i-1][0];
            b[0] = std::sqrt(b[0] - b[1]*b[1] - b[2]*b[2]);
        }
        const auto down = [&](Eigen::MatrixXd& a) {
            for (int i = 0; i < n; ++i) {
                if (i > 0) a.row(i) -= band[i][1]*a.row(i-1);
                if (i > 1) a.row(i) -= band[i][2]*a.row(i-2);
                a.row(i) /= band[i][0];
            }
        };
        p = rhs;
        down(p);
        if (m) {
            down(border);
            s = (corner - border.transpose()*border).llt().solve(foot - border.transpose()*p);
            p -= border*s;
        } else s.resize(0, 2);
        for (int i = n-1; i >= 0; --i) {
            if (i + 1 < n) p.row(i) -= band[i+1][1]*p.row(i+1);
            if (i + 2 < n) p.row(i) -= band[i+2][2]*p.row(i+2);
            p.row(i) /= band[i][0];
        }
    }
};
}  // namespace

struct WindowReference::Impl {
    using Touch = std::array<std::array<char,4>,2>;
    using Stand = std::array<char,2>;
    using Feet = std::array<V2,2>;
    struct Moves { std::vector<V2> pelvis; std::vector<double> lift; std::vector<Feet> feet; };
    struct Need { Vec<30> force; V3 com; V2 pressure; };

    Limits lim;
    double mass = 0;
    MiniDynamics model{DT};
    ArmClearance clearance;
    std::vector<ArmClearance::Arms> arms;  // what the clearance adds
    std::vector<Pose> raw, x;
    std::vector<Rate> v, acc;
    std::vector<Joints> u;
    std::vector<V2> load, out_load;
    std::vector<Pose> out_x;
    std::vector<Rate> out_v;
    std::vector<Joints> out_u;
    std::vector<Touch> touch;
    std::vector<Stand> stand;
    std::vector<Need> need;
    std::vector<Mechanics> mech;
    std::vector<std::array<Foot,2>> feet;
    Moves done, past;
    int now = 0;
    bool started = false;

    explicit Impl(const Limits& l) : lim(l), clearance(l) { for (const auto& link : minisim::detail::links) mass += link.mass; }

    void project() {
        const int n = x.size();
        const Joints low = lim.lower.array() + 0.055, high = lim.upper.array() - 0.055, step = 0.72*DT*lim.speed;
        for (auto& p : x) {
            auto q = p.tail<24>();
            q = q.cwiseMax(low).cwiseMin(high).eval();
            for (int j : {4, 10}) for (int face = 0; face < 2; ++face) {
                const double c = lim.ankle_faces(face,0), b = lim.ankle_faces(face,1);
                const double over = std::max(std::abs(q[j+1]) + c*q[j] - b + 0.09, 0.0)/(1 + c*c), pull = std::min(std::abs(q[j+1]), over);
                q[j] -= (over*(1 + c*c) - pull)/c;
                q[j+1] -= std::copysign(pull, q[j+1]);
            }
        }
        const auto follow = [&](int i, int from) {
            const Joints a = x[from].tail<24>();
            x[i].tail<24>() = x[i].tail<24>().cwiseMax(a - step).cwiseMin(a + step).eval();
        };
        for (int i = 1; i < n; ++i) follow(i, i-1);
        for (int i = n-2; i >= 0; --i) follow(i, i+1);
    }

    void place(std::vector<std::array<Foot,2>>& out) const {
        out.resize(x.size());
        Leg leg;
        for (size_t i = 0; i < x.size(); ++i) {
            const M3 root = matrix(x[i].segment<4>(3));
            for (int side = 0; side < 2; ++side) {
                leg_chain(side, root, x[i].data() + 7 + 6*side, leg);
                out[i][side] = {leg.r, leg.sole + x[i].head<3>()};
            }
        }
    }

    static V3 corner(const Foot& f, int k) { return f.sole + f.r*V3(k < 2 ? -0.08 : 0.08, k%2 ? 0.024 : -0.024, 0); }

    void find_touch() {
        const int n = x.size();
        place(feet);
        touch.resize(n);
        for (int i = 0; i < n; ++i) for (int leg = 0; leg < 2; ++leg) for (int k = 0; k < 4; ++k) {
            const int a = std::max(i-1, 0), b = std::min(i+1, n-1);
            touch[i][leg][k] = corner(feet[i][leg], k)[2] < CONTACT_M
                && (corner(feet[b][leg], k) - corner(feet[a][leg], k)).norm() < CONTACT_SPEED*DT*(b-a);
        }
    }

    void find_stand() {  // without gaps or contacts shorter than 40 ms
        const int n = touch.size();
        stand.resize(n);
        std::vector<char> a(n + 20), b;
        const auto at = [&](const std::vector<char>& c, int i, char outside) { return i < 0 || i >= int(c.size()) ? outside : c[i]; };
        for (int leg = 0; leg < 2; ++leg) {
            a.assign(n + 10, 0);
            for (int i = 0; i < n + 10; ++i) {
                const auto& t = touch[std::clamp(i - 5, 0, n - 1)][leg];
                a[i] = t[0] || t[1] || t[2] || t[3];
            }
            const auto spread = [&](char grow) {  // dilation or erosion by two knots; outside the window nothing stands
                b = a;
                for (int i = 0; i < int(a.size()); ++i) for (int k = -2; k <= 2; ++k) if (at(a, i+k, 0) == grow) b[i] = grow;
                a.swap(b);
            };
            spread(1); spread(0); spread(0); spread(1);
            for (int i = 0; i < n; ++i) stand[i][leg] = a[i + 5];
        }
    }

    // Legs for soles in the world. The pelvis sinks where a standing leg is too short.
    void place_feet(const std::vector<std::array<Foot,2>>& goal, const std::vector<Stand>* held) {
        const int n = x.size();
        std::vector<double> sink(n), wide(n);
        std::vector<std::array<V3,2>> ankle(n);
        for (int i = 0; i < n; ++i) {
            const M3 root = matrix(x[i].segment<4>(3));
            double ceiling = 1e9;
            for (int s = 0; s < 2; ++s) {
                ankle[i][s] = goal[i][s].sole - goal[i][s].r*SITE;
                const bool on = held ? (*held)[i][s] : goal[i][s].sole[2] < goal[i][1-s].sole[2] + RAISED_M;
                if (!on) continue;
                const V3 hip = root*HIP[s];
                const double away = (ankle[i][s] - x[i].head<3>() - hip).head<2>().squaredNorm();
                ceiling = std::min(ceiling, ankle[i][s][2] - hip[2] + std::sqrt(std::max(LEG_M*LEG_M - away, 0.16)));
            }
            sink[i] = std::max(x[i][2] - ceiling, 0.0);
        }
        for (int i = 0; i < n; ++i) for (int k = -2; k <= 2; ++k) wide[i] = std::max(wide[i], sink[std::clamp(i+k, 0, n-1)]);
        smooth(wide, 0.04);
        std::vector<double> miss(n);
        std::vector<Vec<12>> legs(n);
        for (int i = 0; i < n; ++i) {
            x[i][2] -= wide[i];
            const M3 root = matrix(x[i].segment<4>(3));
            for (int s = 0; s < 2; ++s) {
                const V3 way = ankle[i][s] - x[i].head<3>() - root*HIP[s];
                const V3 sole = goal[i][s].sole - x[i].head<3>() + (std::min(LEG_M/way.norm(), 1.0) - 1)*way;
                Vec<6> q = x[i].segment<6>(7 + 6*s);
                Leg leg;
                for (int round = 0;; ++round) {
                    leg_chain(s, root, q.data(), leg);
                    V3 turn = V3::Zero();
                    for (int k = 0; k < 3; ++k) turn += 0.5*leg.r.col(k).cross(goal[i][s].r.col(k));
                    Vec<6> error;
                    error << sole - leg.sole, 0.3*turn;
                    if (round == IK_ROUNDS || error.squaredNorm() < 1e-12) break;
                    Mat<6,6> j;
                    for (int k = 0; k < 6; ++k) j.row(k) << leg.axis[k].cross(leg.sole - leg.at[k]).transpose(), 0.3*leg.axis[k].transpose();
                    Mat<6,6> h = j*j.transpose();
                    h.diagonal().array() += 1e-4;
                    q += h.llt().solve(j*error).cwiseMax(-0.35).cwiseMin(0.35);
                    q = q.cwiseMax(lim.lower.segment<6>(6*s)).cwiseMin(lim.upper.segment<6>(6*s)).eval();
                }
                miss[i] = std::max(miss[i], (leg.sole - sole).norm());
                legs[i].segment<6>(6*s) = q;
            }
        }
        std::vector<double> order = miss;
        std::nth_element(order.begin(), order.begin() + n/10, order.end());
        const double most = std::max(0.02, 1.01*order[n/10]);
        int last = -1;
        for (int i = 0; i <= n; ++i) {  // Between reachable knots the joints are interpolated.
            if (i < n && miss[i] > most) continue;
            for (int k = last + 1; k < i; ++k) {
                const Vec<12> a = legs[last < 0 ? i : last], b = legs[i == n ? last : i];
                x[k].segment<12>(7) = last < 0 || i == n ? a : Vec<12>(a + (b - a)*double(k - last)/(i - last));
            }
            if (i < n) x[i].segment<12>(7) = legs[i];
            last = i;
        }
    }

    void clean() {
        const int n = x.size();
        for (int i = 1; i < n; ++i) if (x[i].segment<4>(3).dot(x[i-1].segment<4>(3)) < 0) x[i].segment<4>(3) *= -1;
        smooth(x, 0.02);
        for (auto& p : x) p.segment<4>(3).normalize();
        project();
        place(feet);
        std::vector<double> low(n);
        for (int i = 0; i < n; ++i) {
            low[i] = std::min(lowest(feet[i][0]), lowest(feet[i][1]));
        }
        std::vector<char> slow(n);
        bool any = false;
        for (int i = 0; i < n; ++i) {
            const int a = std::max(i-1, 0), b = std::min(i+1, n-1);
            slow[i] = low[i] < FLOAT_M && std::abs(low[b] - low[a])/((b-a)*DT) < 0.3;
            any |= slow[i];
        }
        if (any) {
            interpolate(low, slow);
            smooth(low, 0.08);
            for (int i = 0; i < n; ++i) x[i][2] -= low[i];
        }
        // Loaded soles flat on the floor; heel strike and push-off keep their pitch.
        find_touch();
        find_stand();
        std::vector<V2> flat(n);
        for (int i = 0; i < n; ++i) flat[i] = V2(stand[i][0], stand[i][1]);
        smooth(flat, 0.03);
        for (int i = 0; i < n; ++i) for (int s = 0; s < 2; ++s) {
            Foot& f = feet[i][s];
            const double yaw = std::atan2(f.r(1,0), f.r(0,0));
            double pitch = std::asin(std::clamp(-f.r(2,0), -1.0, 1.0)), roll = std::atan2(f.r(2,1), f.r(2,2));
            pitch -= flat[i][s]*std::clamp(pitch, -FLAT_RAD, FLAT_RAD);
            roll *= 1 - flat[i][s];
            f.r = (Eigen::AngleAxisd(yaw, V3::UnitZ())*Eigen::AngleAxisd(pitch, V3::UnitY())*Eigen::AngleAxisd(roll, V3::UnitX())).toRotationMatrix();
            f.sole[2] += flat[i][s]*(0.081*std::abs(std::sin(pitch)) - f.sole[2]);
        }
        const auto goal = feet;
        place_feet(goal, nullptr);
        project();
    }

    // Forces that the motion needs from the floor.
    void wrench() {
        const int n = x.size();
        v.resize(n); acc.resize(n); need.resize(n); mech.resize(n);
        for (int i = 0; i < n; ++i) {
            const int a = std::max(i-1, 0), b = std::min(i+1, n-1);
            const double h = (b-a)*DT;
            v[i].head<3>() = (x[b].head<3>() - x[a].head<3>())/h;
            const Eigen::Quaterniond p(x[a][3], x[a][4], x[a][5], x[a][6]), q(x[b][3], x[b][4], x[b][5], x[b][6]);
            Eigen::Quaterniond d = p.conjugate()*q;
            if (d.w() < 0) d.coeffs() *= -1;
            const double s = d.vec().norm();
            v[i].segment<3>(3) = s < 1e-12 ? V3(V3::Zero()) : V3(d.vec()*(2*std::atan2(s, d.w())/(s*h)));
            v[i].tail<24>() = (x[b].tail<24>() - x[a].tail<24>())/h;
        }
        static thread_local std::vector<Rate> even;
        even = v;
        smooth(even, 0.018);
        for (int i = 0; i < n; ++i) {
            const int a = std::max(i-1, 0), b = std::min(i+1, n-1);
            acc[i] = (even[b] - even[a])/((b-a)*DT);
            model.mechanics(x[i], v[i], mech[i]);
            Need& w = need[i];
            w.force.noalias() = mech[i].M*acc[i] + mech[i].bias;
            w.com = mech[i].com;
            const V3 moment = matrix(x[i].segment<4>(3))*w.force.segment<3>(3);
            w.pressure = x[i].head<2>() + (V2(-moment[1], moment[0]) - x[i][2]*w.force.head<2>())/std::max(w.force[2], 60.0);
        }
    }

    // Contact forces that explain the motion best: loads, and torques if wanted.
    void forces(bool torque) {
        const int n = x.size();
        load.assign(n, V2::Zero());
        if (torque) u.resize(n);
        NonNegative<32> fit;
        for (int i = 0; i < n; ++i) {
            const M3 root = matrix(x[i].segment<4>(3));
            Eigen::Matrix<double,6,32> g;
            V3 ray[32], arm[32];
            int owner[32];
            fit.n = 0;
            for (int leg = 0; leg < 2; ++leg) for (int k = 0; k < 4; ++k) if (touch[i][leg][k]) {
                const Foot f{mech[i].foot_rotation[leg], mech[i].feet.row(leg).transpose()};
                const V3 p = corner(f, k);
                for (const V3& r : {V3(MU,0,1), V3(-MU,0,1), V3(0,MU,1), V3(0,-MU,1)}) {
                    const int c = fit.n++;
                    ray[c] = r;
                    arm[c] = p - f.sole;
                    owner[c] = leg;
                    g.col(c) << r, 4*(root.transpose()*(p - x[i].head<3>()).cross(r));
                }
            }
            V3 push[2] = {V3::Zero(), V3::Zero()}, twist[2] = {V3::Zero(), V3::Zero()};
            if (fit.n) {
                Vec<6> goal = need[i].force.head<6>();
                goal.tail<3>() *= 4;
                contact_fit(g, goal, fit);
                for (int c = 0; c < fit.n; ++c) {
                    load[i][owner[c]] += fit.x[c];
                    push[owner[c]] += fit.x[c]*ray[c];
                    twist[owner[c]] += fit.x[c]*arm[c].cross(ray[c]);
                }
                load[i] /= std::max(mass*GRAVITY, load[i].sum());
            }
            if (!torque) continue;
            Vec<30> t = need[i].force + 0.05*v[i];
            for (int leg = 0; leg < 2; ++leg)
                t -= mech[i].J.middleRows<3>(6*leg).transpose()*push[leg] + mech[i].J.middleRows<3>(6*leg+3).transpose()*twist[leg];
            u[i] = t.tail<24>();
        }
    }

    V2 in_support(int i) const {  // nearest place to the needed pressure inside the used part of the standing soles
        NonNegative<8> fit;
        V2 place[8];
        for (int leg = 0; leg < 2; ++leg) if (stand[i][leg]) {
            const Foot f{mech[i].foot_rotation[leg], mech[i].feet.row(leg).transpose()};
            for (int k = 0; k < 4; ++k) place[fit.n++] = (f.sole + INNER_SOLE*(corner(f, k) - f.sole)).head<2>() - need[i].pressure;
        }
        for (int a = 0; a < fit.n; ++a) {
            fit.c[a] = 1e4;
            for (int b = 0; b < fit.n; ++b) fit.h(a,b) = place[a].dot(place[b]) + 1e4 + (a == b ? 1e-7 : 0);
        }
        fit.solve();
        V2 out = V2::Zero();
        for (int a = 0; a < fit.n; ++a) out += fit.x[a]*place[a];
        return need[i].pressure + out/fit.x.head(fit.n).sum();
    }

    void balance(const V2& home) {
        const int n = x.size(), known = started ? int(past.lift.size()) : 1;
        wrench();
        forces(false);
        struct Span { int leg, from, to; };
        std::vector<Span> spans;
        std::vector<std::array<int,2>> phase(n, {-1, -1});
        for (int leg = 0; leg < 2; ++leg) for (int i = 0; i < n; ++i) if (stand[i][leg]) {
            if (i == 0 || !stand[i-1][leg]) spans.push_back({leg, i, i});
            spans.back().to = i + 1;
            phase[i][leg] = spans.size() - 1;
        }
        std::vector<V2> share(n), support(n), arm(n);
        std::vector<double> omega2(n), height(n);
        std::vector<char> on(n);
        std::vector<std::array<V2,2>> way(n);
        std::vector<V2> reach(n);
        place(feet);
        static thread_local PathProblem base, p;
        base.resize(n, spans.size());
        using E = PathProblem::Entry;
        for (int i = 0; i < n; ++i) {
            on[i] = stand[i][0] || stand[i][1];
            for (int leg = 0; leg < 2; ++leg) share[i][leg] = stand[i][leg] ? std::max(load[i][leg], 0.02) : 0;
            share[i] /= std::max(share[i].sum(), 1e-9);
            height[i] = std::max(need[i].com[2], 0.3);
            omega2[i] = on[i] ? std::max(need[i].force[2], 0.0)/(mass*height[i]) : 0;
            support[i] = on[i] ? in_support(i) : need[i].pressure;
            arm[i] = on[i] ? V2(need[i].com.head<2>() - support[i]) : V2(V2::Zero());
            const M3 root = matrix(x[i].segment<4>(3));
            for (int leg = 0; leg < 2; ++leg) {
                const V3 w = x[i].head<3>() + root*HIP[leg] - (feet[i][leg].sole - feet[i][leg].r*SITE);
                way[i][leg] = w.head<2>();
                reach[i][leg] = std::sqrt(std::max(LEG_M*LEG_M - w[2]*w[2], 0.0025));
            }
        }
        const auto footholds = [&](int i, double w) {
            return std::array<E,2>{{{phase[i][0], w*share[i][0]}, {phase[i][1], w*share[i][1]}}};
        };
        constexpr double H2 = 1/(DT*DT);
        for (int i = 1; i + 1 < n; ++i) {
            const V2 goal = on[i] ? V2(omega2[i]*(need[i].pressure - support[i])) : V2(-need[i].force.head<2>()/mass);
            base.add<3,2>({{{i-1, H2}, {i, -2*H2 - omega2[i]}, {i+1, H2}}}, footholds(i, omega2[i]), goal);
        }
        for (int i = 0; i < n; ++i) {
            for (int leg = 0; leg < 2; ++leg) if (stand[i][leg])
                base.add<1,1>({{{i, LEG_WEIGHT}}}, {{{phase[i][leg], -LEG_WEIGHT}}}, LEG_WEIGHT*(done.feet[i][leg] - done.pelvis[i]));
            base.add<1,1>({{{i, PLACE_WEIGHT}}}, {{{-1, 0}}}, PLACE_WEIGHT*(home - done.pelvis[i]));
        }
        const Moves& fixed = started ? past : done;
        for (int i = 0; i < known; ++i) base.add<1,1>({{{i, FIXED}}}, {{{-1, 0}}}, FIXED*(fixed.pelvis[i] - done.pelvis[i]));
        for (int k = 0; k < int(spans.size()); ++k) {
            base.add<1,1>({{{-1, 0}}}, {{{k, 0.1}}}, V2::Zero());
            const auto& s = spans[k];
            if (s.from >= known) continue;
            const int i = std::min(s.to, known) - 1;
            base.add<1,1>({{{-1, 0}}}, {{{k, FIXED}}}, FIXED*(fixed.feet[i][s.leg] - done.feet[i][s.leg]));
        }
        if (known > 1) {  // At the end of the window the added motion must be able to come to rest over the feet.
            const double rate = std::sqrt(GRAVITY/height[n-1]), w = END_WEIGHT*rate*rate;
            base.add<2,2>({{{n-1, w*(1 + 1/(DT*rate))}, {n-2, -w/(DT*rate)}}}, footholds(n-1, -w), V2::Zero());
        }
        Eigen::MatrixXd shift = Eigen::MatrixXd::Zero(n, 2), step = Eigen::MatrixXd::Zero(spans.size(), 2);
        const auto moved = [&](int k) { return k < 0 ? V2(V2::Zero()) : V2(step.row(k).transpose()); };
        for (int round = 0; round < LIMIT_ROUNDS; ++round) {
            p = base;
            for (int i = 0; i < n; ++i) {
                if (!on[i]) continue;
                const V2 mine = shift.row(i).transpose();
                const V2 lean = arm[i] + mine - share[i][0]*moved(phase[i][0]) - share[i][1]*moved(phase[i][1]);
                const double most = LEAN*height[i], size = lean.norm();
                if (size > most)
                    p.add<1,2>({{{i, LEAN_WEIGHT}}}, footholds(i, -LEAN_WEIGHT), LEAN_WEIGHT*(lean*(most/size) - arm[i]));
                for (int leg = 0; leg < 2; ++leg) if (stand[i][leg] && i >= known) {
                    const V2 far = way[i][leg] + mine - moved(phase[i][leg]);
                    if (far.norm() > reach[i][leg])
                        p.add<1,1>({{{i, REACH_WEIGHT}}}, {{{phase[i][leg], -REACH_WEIGHT}}},
                                   REACH_WEIGHT*(far*(reach[i][leg]/far.norm()) - way[i][leg]));
                }
            }
            p.solve(shift, step);
        }
        // Free fall: the pelvis takes the arc of gravity, the legs take the difference.
        base.resize(n, 0);
        for (int i = 1; i + 1 < n; ++i) {
            const double w = on[i] ? 0.03 : 1;
            base.add<3,1>({{{i-1, w*H2}, {i, -2*w*H2}, {i+1, w*H2}}}, {{{-1, 0}}}, V2(on[i] ? 0 : -need[i].force[2]/mass, 0));
        }
        for (int i = 0; i < n; ++i) {
            const double w = i < known ? FIXED : HEIGHT_WEIGHT*(on[i] ? 1 : 0.1);
            base.add<1,1>({{{i, w}}}, {{{-1, 0}}}, V2(w*((i < known ? fixed.lift[i] : 0) - done.lift[i]), 0));
        }
        Eigen::MatrixXd lift, none;
        base.solve(lift, none);

        std::vector<V2> path(n);
        const auto blend = [](double t) { return t*t*(3 - 2*t); };
        auto goal = feet;
        const Moves held = fixed;
        for (int leg = 0; leg < 2; ++leg) {
            V2 from = V2::Zero();
            int start = 0;
            for (int k = 0; k <= int(spans.size()); ++k) {
                const bool end = k == int(spans.size());
                if (!end && spans[k].leg != leg) continue;
                const int stop = end ? n : spans[k].from;
                const V2 to = end ? from : V2(step.row(k).transpose());
                for (int i = start; i < stop; ++i) path[i] = from + blend(double(i - start + 1)/(stop - start + 1))*(to - from);
                if (end) break;
                for (int i = spans[k].from; i < spans[k].to; ++i) path[i] = to;
                from = to;
                start = spans[k].to;
            }
            for (int i = 0; i < known; ++i) path[i] = held.feet[i][leg] - done.feet[i][leg];
            if (known > 1 && !stand[known-1][leg]) {  // This foot is in the air now: go on from where it is.
                int stop = n;
                V2 to = path[known-1];
                for (int k = 0; k < int(spans.size()); ++k)
                    if (spans[k].leg == leg && spans[k].from >= known) { stop = spans[k].from; to = step.row(k).transpose(); break; }
                const V2 here = path[known-1];
                for (int i = known; i < stop; ++i) path[i] = here + blend(double(i - known + 1)/(stop - known + 1))*(to - here);
            }
            for (int i = 0; i < n; ++i) {
                done.feet[i][leg] += path[i];
                goal[i][leg].sole.head<2>() += path[i];
            }
        }
        for (int i = 0; i < n; ++i) {
            x[i].head<2>() += shift.row(i).transpose();
            x[i][2] += lift(i,0);
            done.pelvis[i] += shift.row(i).transpose();
            done.lift[i] += lift(i,0);
        }
        place_feet(goal, &stand);
        std::vector<Vec<12>> legs(n);
        for (int i = 0; i < n; ++i) legs[i] = x[i].segment<12>(7);
        smooth(legs, 0.012);
        for (int i = 0; i < n; ++i) x[i].segment<12>(7) = legs[i];
        project();
    }

    void advance(const double (*poses)[31], int ahead, double offset) {
        std::vector<Pose> next;
        V2 home = V2::Zero();
        if (started) {
            const int here = std::min(now + ahead, int(raw.size()) - 1), keep = std::min(here, int(PAST));
            next.assign(raw.begin() + here - keep, raw.begin() + here);
            arms.erase(arms.begin(), arms.begin() + here - keep);
            past = {{done.pelvis.begin() + here - keep, done.pelvis.begin() + here + 1}, {done.lift.begin() + here - keep, done.lift.begin() + here + 1},
                    {done.feet.begin() + here - keep, done.feet.begin() + here + 1}};
            home = past.pelvis.back()*std::exp(-ahead*DT/RETURN_S);
            now = keep;
        } else {
            now = 0;
            arms.clear();
        }
        for (int i = 0; i < FUTURE; ++i) {
            const double t = std::min((i*DT + offset)/POSE_DT, double(POSES - 1));
            const int k = std::min(int(t), POSES - 2);
            const double f = t - k;
            const Pose a = Eigen::Map<const Pose>(poses[k]);
            Pose b = Eigen::Map<const Pose>(poses[k+1]);
            if (a.segment<4>(3).dot(b.segment<4>(3)) < 0) b.segment<4>(3) *= -1;
            Pose p = a + f*(b - a);
            p.segment<4>(3).normalize();
            next.push_back(p);
        }
        raw = next;
        x = raw;
        for (size_t i = now + 1; i < arms.size(); ++i) arms[i] *= KEEP;
        if (arms.empty()) arms.push_back(ArmClearance::Arms::Zero());
        while (arms.size() < x.size()) arms.push_back(FADE*arms.back());
        clearance.improve(x, started ? now + 1 : 0, started ? CLEARING : FIRST_CLEARING, arms);
        for (size_t i = 0; i < x.size(); ++i) x[i].tail<10>() += arms[i];
        clean();
        find_touch();
        find_stand();
        const int n = x.size();
        done = {std::vector<V2>(n, home), std::vector<double>(n, 0.0), std::vector<Feet>(n, Feet{home, home})};
        for (auto& p : x) p.head<2>() += home;
        for (int pass = 0; pass < PASSES; ++pass) balance(home);
        wrench();
        forces(true);
        smooth(u, 0.016);
        smooth(load, 0.016);
        out_x.assign(x.begin() + now, x.end());
        out_v.assign(v.begin() + now, v.end());
        out_u.assign(u.begin() + now, u.end());
        out_load.assign(load.begin() + now, load.end());
        const Joints limit = EFFORT*lim.effort;
        for (auto& t : out_u) t = t.cwiseMax(-limit).cwiseMin(limit).eval();
        started = true;
    }
};

WindowReference::WindowReference(const Limits& limits) : impl_(std::make_unique<Impl>(limits)) {}
WindowReference::~WindowReference() = default;
void WindowReference::reset() { impl_->started = false; }
void WindowReference::advance(const double (*poses)[31], int ahead, double offset) { impl_->advance(poses, ahead, offset); }
const std::vector<Pose>& WindowReference::x() const { return impl_->out_x; }
const std::vector<Rate>& WindowReference::v() const { return impl_->out_v; }
const std::vector<Joints>& WindowReference::u() const { return impl_->out_u; }
const std::vector<V2>& WindowReference::load() const { return impl_->out_load; }
}  // namespace codemimic::online
