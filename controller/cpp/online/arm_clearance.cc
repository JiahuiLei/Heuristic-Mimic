#include "arm_clearance.h"

#include <Eigen/Cholesky>

#include "filters.h"
#include "soles.h"

namespace codemimic::online {
namespace {
#include "body_shape.inc"

constexpr double GAP = 0.02, TURN = 0.1, DAMPING = 0.002;  // wanted gap (m), largest joint change per pass (rad)
constexpr int SPREAD = 6, JOIN = 15;                       // knots by which an arm leaves earlier; from the executed poses on
constexpr double SMOOTH = 6.25;                            // knots
constexpr int LINKS = 25, TORSO = 14, ARM[2] = {15, 20}, BALLS = std::size(SPHERES), FACES = std::size(PLANES);
constexpr int PARENT[LINKS] = {-1, 0,1,2,3,4,5, 0,7,8,9,10,11, 0,13, 14,15,16,17,18, 14,20,21,22,23};
constexpr int AXIS[LINKS] = {0, 1,0,2,1,1,0, 1,0,2,1,1,0, 0,2, 1,0,2,1,0, 1,0,2,1,0};
static_assert(BALLS == 20 && FACES == 26);
}  // namespace

ArmClearance::ArmClearance(const Limits& limits) : low_(limits.lower.tail<10>()), high_(limits.upper.tail<10>()) {
    const int n = std::size(HULLS);
    for (int from = 0, to; from < n; from = to) {
        V3 low = V3::Constant(1e9), high = -low;
        for (to = from; to < n && HULLS[to].link == HULLS[from].link; ++to)
            for (int k = 0; k < FACES; ++k) for (int a = 0; a < 3; ++a) {
                if (PLANES[k][a] == 1) high[a] = std::max(high[a], HULLS[to].reach[k]);
                if (PLANES[k][a] == -1) low[a] = std::min(low[a], -HULLS[to].reach[k]);
            }
        parts_.push_back({HULLS[from].link, from, to, 0.5*(low + high), 0.5*(high - low).norm()});
    }
}

// Frame of link l in the pelvis frame, from that of its parent.
ArmClearance::Frame ArmClearance::attach(const Frame& parent, int l, double q) {
    const auto& link = minisim::detail::links[l];
    Frame f;
    f.p = parent.p + parent.r*V3(link.r[0], link.r[1], link.r[2]);
    M3 r = parent.r;
    if (link.sine != 0) {
        r.col(1) = link.cosine*parent.r.col(1) + link.sine*parent.r.col(2);
        r.col(2) = link.cosine*parent.r.col(2) - link.sine*parent.r.col(1);
    }
    const int a = AXIS[l], b = (a + 1)%3, c = (a + 2)%3;
    const double cosine = std::cos(q), sine = std::sin(q);
    f.axis = f.r.col(a) = r.col(a);
    f.r.col(b) = cosine*r.col(b) + sine*r.col(c);
    f.r.col(c) = cosine*r.col(c) - sine*r.col(b);
    return f;
}

void ArmClearance::Arm::push(int link, const V3& p, const V3& normal, double missing) {
    Vec<5> row = Vec<5>::Zero();
    for (int j = 0; j <= link; ++j) row[j] = normal.dot(f[j].axis.cross(p - f[j].p));
    h += row*row.transpose();
    g += row*missing;
    close = true;
}

void ArmClearance::improve(const std::vector<Pose>& x, int fixed, int passes, std::vector<Arms>& shift) {
    const int n = x.size() - fixed;
    if (n <= 0) return;
    rows_.resize(n); along_.resize(n); near_.resize(n); wide_.resize(n);
    for (int i = 0; i < n; ++i) {
        auto& f = rows_[i].body;
        f[0] = {M3::Identity(), V3::Zero(), V3::Zero()};
        for (int l = 1; l <= TORSO; ++l) f[l] = attach(f[PARENT[l]], l, x[fixed + i][6 + l]);
    }
    for (int pass = 0; pass < passes; ++pass) {
        for (int i = 0; i < n; ++i) {
            Row& row = rows_[i];
            for (int side = 0; side < 2; ++side) {
                Arm& a = row.arm[side];
                for (int j = 0; j < 5; ++j) {
                    const int k = 5*side + j;
                    a.f[j] = attach(j ? a.f[j-1] : row.body[TORSO], ARM[side] + j, x[fixed + i][21 + k] + shift[fixed + i][k]);
                }
                a.h = DAMPING*Mat<5,5>::Identity();
                a.g.setZero();
                a.close = false;
            }
            for (int s = 0; s < BALLS; ++s) {
                const auto& ball = SPHERES[s];
                const int side = ball.link >= ARM[1];
                const Frame& f = row.arm[side].f[ball.link - ARM[side]];
                row.ball[s] = f.p + f.r*V3(ball.at[0], ball.at[1], ball.at[2]);
            }
        }
        for (int s = 0; s < BALLS; ++s) for (const Part& part : parts_) {
            const int side = SPHERES[s].link >= ARM[1], link = SPHERES[s].link - ARM[side];
            const double far = SPHERES[s].radius + GAP, close = (part.radius + far)*(part.radius + far);
            bool any = false;
            for (int i = 0; i < n; ++i) {
                const Frame& f = rows_[i].body[part.link];
                const V3 p = f.r.transpose()*(rows_[i].ball[s] - f.p);
                near_[i] = (p - part.center).squaredNorm() < close;
                if (!near_[i]) continue;
                any = true;
                for (int k = 0; k < FACES; ++k) along_[i][k] = PLANES[k][0]*p[0] + PLANES[k][1]*p[1] + PLANES[k][2]*p[2];
            }
            if (!any) continue;
            for (int h = part.from; h < part.to; ++h) {
                const double* reach = HULLS[h].reach;
                int apart = 0;  // the plane that separated this pair last
                const auto touches = [&](int i) {
                    if (!near_[i] || along_[i][apart] - reach[apart] >= far) return false;
                    for (int k = 0; k < FACES; ++k) if (along_[i][k] - reach[k] >= far) { apart = k; return false; }
                    return true;
                };
                for (int i = 0; i < n; ++i) {
                    if (!touches(i)) continue;
                    int end = i + 1;
                    while (end < n && touches(end)) ++end;
                    // One way out for the whole contact, the shortest one: an arm that changes sides would have to pass through.
                    int best = 0;
                    double most = -1e9;
                    for (int k = 0; k < FACES; ++k) {
                        double low = 1e9;
                        for (int j = i; j < end && low > most; ++j) low = std::min(low, along_[j][k] - reach[k]);
                        if (low > most) { most = low; best = k; }
                    }
                    const V3 way(PLANES[best][0], PLANES[best][1], PLANES[best][2]);
                    for (; i < end; ++i)
                        rows_[i].arm[side].push(link, rows_[i].ball[s], rows_[i].body[part.link].r*way, far - along_[i][best] + reach[best]);
                }
            }
        }
        change_.assign(n, Arms::Zero());
        bool any = false;
        for (int i = 0; i < n; ++i) {
            Row& row = rows_[i];
            for (int a = 0; a < BALLS/2; ++a) for (int b = BALLS/2; b < BALLS; ++b) {
                const V3 way = row.ball[a] - row.ball[b];
                const double apart = SPHERES[a].radius + SPHERES[b].radius + GAP;
                if (way.squaredNorm() >= apart*apart) continue;
                const double size = way.norm();
                row.arm[0].push(SPHERES[a].link - ARM[0], row.ball[a], way/size, 0.5*(apart - size));
                row.arm[1].push(SPHERES[b].link - ARM[1], row.ball[b], -way/size, 0.5*(apart - size));
            }
            for (int side = 0; side < 2; ++side) if (row.arm[side].close) {
                change_[i].segment<5>(5*side) = row.arm[side].h.llt().solve(row.arm[side].g).cwiseMax(-TURN).cwiseMin(TURN);
                any = true;
            }
        }
        if (!any) return;
        for (int i = 0; i < n; ++i) {
            Arms up = change_[i], down = -change_[i];
            for (int k = std::max(0, i - SPREAD); k <= std::min(n-1, i + SPREAD); ++k) {
                up = up.cwiseMax(change_[k]);
                down = down.cwiseMax(-change_[k]);
            }
            wide_[i] = (up.array() > down.array()).select(up, -down);
        }
        smooth_samples(wide_, SMOOTH);
        for (int i = 0; i < n; ++i) {
            const double t = fixed ? std::min(double(i + 1)/JOIN, 1.0) : 1;
            const Arms q = x[fixed + i].tail<10>();
            shift[fixed + i] = (q + shift[fixed + i] + t*t*(3 - 2*t)*wide_[i]).cwiseMax(low_).cwiseMin(high_) - q;
        }
    }
}
}  // namespace codemimic::online
