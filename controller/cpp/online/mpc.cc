#include "mpc.h"
#include "../minisim/r1.hpp"

#include <Eigen/Cholesky>
#include <omp.h>

#include <numeric>

namespace codemimic::online {
namespace {
constexpr double UNIT = 0.008;  // The weights belong to knots of 8 ms.
constexpr double PLACE = 180, SLIP = 4, JOINT = 600, SPEED = 80, TILT = 60, END = 20;
constexpr double EFFORT = 0.05, ANKLE_PITCH = 0.1, ANKLE_ROLL = 3.0;
constexpr double TORQUE = 0.84;  // share of the rated effort in the plan
constexpr double HEADING = 0.1;  // rad; beyond this the reference turns with the robot
constexpr double LOST_M = 0.25, LOST_RAD = 0.8, LOST_COST = 2e4;
constexpr double LANDING = 0.064;  // s by which a sole is flat before it lands
constexpr double ALPHAS[] = {1.0, 0.5, 0.25, 0.08};
constexpr double WILD = 160, STEEP = 650;  // A derivative or gain beyond this sits on a contact change.

const Error& weights() {
    static const Error w = [] {
        Error a;
        a << 0, 0, 320, 360, 360, 30, Joints::Constant(62), 85, 85, 28, 35, 35, 12, Joints::Constant(2.5);
        return a;
    }();
    return w;
}

// Mean over neighbors in time, for knots of uneven length.
template<class T> void smooth(const std::vector<T>& in, std::vector<T>& out, const std::vector<int>& at,
                              const std::vector<int>& length, double sigma) {
    const int n = in.size();
    out.resize(n);
    for (int i = 0; i < n; ++i) {
        const double center = at[i] + 0.5*length[i];
        double total = 0;
        out[i].setZero();
        for (int j = 0; j < n; ++j) {
            const double z = (at[j] + 0.5*length[j] - center)/sigma;
            if (std::abs(z) > 4) continue;
            const double w = length[j]*std::exp(-0.5*z*z);
            out[i] += w*in[j];
            total += w;
        }
        out[i] /= total;
    }
}

minisim::State mini_state(const Pose& q, const Rate& v) {
    minisim::State s;
    for (int i=0;i<31;++i) s.x[i]=q[i];
    for (int i=0;i<30;++i) s.v[i]=v[i];
    return s;
}

void difference(const Pose& center, const Pose& q, Error& out) {
    out.head<3>()=q.head<3>()-center.head<3>();
    out.segment<24>(6)=q.tail<24>()-center.tail<24>();
    const Eigen::Quaterniond a(center[3],center[4],center[5],center[6]), b(q[3],q[4],q[5],q[6]);
    const Eigen::Quaterniond delta=a.conjugate()*b;
    const double s=delta.vec().norm();
    const double scale=s<1e-12 ? 2. : 2.*std::atan2(s,std::abs(delta.w()))/s;
    out.segment<3>(3)=std::copysign(scale,delta.w())*delta.vec();
}

#ifdef CODEMIMIC_PORTABLE
using Quat=Vec<4>;
double yaw(const Quat& q) {
    return std::atan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]*q[2]+q[3]*q[3]));
}
Quat turn(double angle) { return Quat(std::cos(angle/2),0.,0.,std::sin(angle/2)); }
Quat product(const Quat& a,const Quat& b) {
    const auto p=Eigen::Quaterniond(a[0],a[1],a[2],a[3])*Eigen::Quaterniond(b[0],b[1],b[2],b[3]);
    return Quat(p.w(),p.x(),p.y(),p.z());
}
Mat<3,3> rotation(const Quat& q) { return Eigen::Quaterniond(q[0],q[1],q[2],q[3]).toRotationMatrix(); }
#endif
}  // namespace

#ifdef CODEMIMIC_PORTABLE
Mpc::Mpc(double timestep, const Limits& limits, std::vector<int> steps, int threads)
    : dt_(timestep), lim_(limits), steps_(std::move(steps)), threads_(threads) {
    weight_ = 0;
    for (const auto& link : minisim::detail::links) weight_ += 9.81*link.mass;
#else
Mpc::Mpc(const mjModel* model, const Limits& limits, std::vector<int> steps, int threads)
    : m_(model), feet_{id(model, mjOBJ_SITE, "left_foot"), id(model, mjOBJ_SITE, "right_foot")},
      dt_(model->opt.timestep), lim_(limits), steps_(std::move(steps)), threads_(threads) {
    if (m_->nq != 31 || m_->nv != 30 || m_->nu != 24) throw std::invalid_argument("Expected the R1 model");
    weight_ = mj_getTotalmass(m_)*9.81;
#endif
    if (!(dt_>0) || threads_<1) throw std::invalid_argument("Invalid MPC timestep or worker count");
    if (steps_.size() < 2) throw std::invalid_argument("Expected at least two knots");
    for (int s : steps_)
        if (s < 1 || (s & (s-1))) throw std::invalid_argument("Knot lengths must be powers of two");
    starts_.resize(steps_.size());
    std::exclusive_scan(steps_.begin(), steps_.end(), starts_.begin(), 0);
    length_ = starts_.back() + steps_.back();
    lead_ = std::lround(LANDING/dt_);
    const int n = steps_.size();
#ifndef CODEMIMIC_PORTABLE
    for (int i = 0; i < std::max<int>(threads_, std::size(ALPHAS)); ++i) data_.push_back(make_data(m_));
    for (int i = 0; i < threads_; ++i) dynamics_.push_back(std::make_unique<Dynamics>(m_));
#endif
    for (int i=0;i<threads_;++i) mini_dynamics_.push_back(std::make_unique<MiniDynamics>(dt_));
    wild_.resize(n); steep_.resize(n);
    center_.resize(length_); target_.resize(length_);
    trials_.resize(std::size(ALPHAS));
    for (auto* t : {&best_, &trials_[0], &trials_[1], &trials_[2], &trials_[3]}) {
        t->path.resize(length_);
        t->knots.resize(n);
    }
    place_.resize(n); slip_.resize(n); normal_.resize(n); load_.resize(n); bearing_.resize(n);
    A_.resize(n); B_.resize(n); raw_.resize(n); delta_.resize(n); change_.resize(n);
    gains_.assign(n, Gains::Zero());
}

void Mpc::soles(int worker, const Pose& q, Vec<6>& place, Vec<4>& normal,
                FootMap& jac, TiltMap& tilt, bool prepared) const {
    const V3 origin(q[0],q[1],0.);
#ifndef CODEMIMIC_PORTABLE
    if (!mini_) {
        mjData* d=data_[worker].get();
        if (!prepared) {
            mju_copy(d->qpos,q.data(),31);
            mj_kinematics(m_,d);
            mj_comPos(m_,d);
        }
        for (int leg=0;leg<2;++leg) {
            const int s=feet_[leg];
            Mat<3,30> turn;
            mj_jacSite(m_,d,jac.data()+90*leg,turn.data(),s);
            tilt.middleRows<2>(2*leg)=turn.topRows<2>();
            place.segment<3>(3*leg)=vec<3>(d->site_xpos+3*s)-origin;
            normal.segment<2>(2*leg)=V2(-d->site_xmat[9*s+5],d->site_xmat[9*s+2]);
        }
        jac.leftCols<2>().setZero();
        return;
    }
#endif
    minisim::FeetOut feet;
    minisim::feet(mini_state(q,Rate::Zero()),feet);
    for (int leg=0;leg<2;++leg) {
        using FloatJac=Eigen::Matrix<float,3,30,Eigen::RowMajor>;
        jac.middleRows<3>(3*leg)=Eigen::Map<const FloatJac>(feet.jacp[leg][0]).cast<double>();
        tilt.middleRows<2>(2*leg)=Eigen::Map<const FloatJac>(feet.jacr[leg][0]).topRows<2>().cast<double>();
        place.segment<3>(3*leg)=Eigen::Map<const Eigen::Vector3f>(feet.pos[leg]).cast<double>()-origin;
        normal.segment<2>(2*leg)=V2(-feet.rot[leg][5],feet.rot[leg][2]);
    }
    jac.leftCols<2>().setZero();
}

// Sole places, speeds and normals of the reference at the knots.
void Mpc::describe(const Path& reference, const std::vector<V2>& load) {
    FootMap jac;
    TiltMap tilt;
    for (int i = 0; i < int(steps_.size()); ++i) {
        const int k = starts_[i];
        soles(0,reference.x[k],place_[i],normal_[i],jac,tilt,false);
        slip_[i]=jac*reference.v[k];
        for (int leg = 0; leg < 2; ++leg) {
            double soon = 0;
            for (int j = k; j <= k + lead_; ++j) soon = std::max(soon, load[j][leg]);
            bearing_[i][leg] = std::sqrt(soon);
        }
        load_[i] = load[k];
    }
}

#ifndef CODEMIMIC_PORTABLE
V2 Mpc::loads(const mjData* d) const {
    V2 out = V2::Zero();
    for (int i = 0; i < d->ncon; ++i) {
        const mjContact& c = d->contact[i];
        if (c.efc_address < 0) continue;
        for (int leg = 0; leg < 2; ++leg) {
            const int body = m_->site_bodyid[feet_[leg]];
            const bool second = m_->geom_bodyid[c.geom[1]] == body;
            if (!second && m_->geom_bodyid[c.geom[0]] != body) continue;
            mjtNum f[6];
            mj_contactForce(m_, d, i, f);
            out[leg] += (second ? 1 : -1)*(f[0]*c.frame[2] + f[1]*c.frame[5] + f[2]*c.frame[8])/weight_;
        }
    }
    return out;
}
#endif

// Residuals, cost and half gradient at knot i, from the position stage of the physics step that starts there.
void Mpc::observe(int worker, int i, Trial& out) const {
    Knot& k = out.knots[i];
    const int start=starts_[i];
    const Pose& pose=out.path.x[start];
    const Rate& rate=out.path.v[start];
    difference(target_.x[start],pose,k.error);
    k.error.tail<30>()=rate-target_.v[start];
    soles(worker,pose,k.place,k.tilted,k.foot,k.tilt,true);
    k.tilted-=normal_[i];
    for (int leg = 0; leg < 2; ++leg) {
        k.tilt.middleRows<2>(2*leg)*=bearing_[i][leg];
        k.tilted.segment<2>(2*leg)*=bearing_[i][leg];
    }
    k.place -= place_[i];
    k.slip = k.foot*rate - slip_[i];

    const auto q=pose.tail<24>();
    const auto dq=rate.tail<24>();
    Joints joint = q - q.cwiseMax((lim_.lower.array() + 0.045).matrix()).cwiseMin((lim_.upper.array() - 0.045).matrix());
    for (int face = 0; face < 2; ++face) {
        const double c = lim_.ankle_faces(face,0), b = lim_.ankle_faces(face,1);
        for (int j : {4, 10}) {
            const double over = std::max(0.0, std::abs(q[j+1]) + c*q[j] - b + 0.06);
            joint[j] += c*over;
            joint[j+1] += q[j+1] < 0 ? -over : over;
        }
    }
    const auto active = [](const Joints& a, double w) -> Joints { return (a.array() != 0).select(Joints::Constant(w*w), Joints::Zero()); };
    k.near = active(joint, JOINT);
    const Joints cap = 0.75*lim_.speed;
    const Joints fast = dq - dq.cwiseMax(-cap).cwiseMin(cap);
    k.fast = active(fast, SPEED);

    const Error w2 = weights().array().square();
    const bool last = i + 1 == int(steps_.size());
    const double scale = steps_[i]*dt_/UNIT;
    double cost = scale*(k.error.cwiseAbs2().dot(w2) + PLACE*PLACE*k.place.squaredNorm() + SLIP*SLIP*k.slip.squaredNorm()
                         + JOINT*JOINT*joint.squaredNorm() + SPEED*SPEED*fast.squaredNorm() + TILT*TILT*k.tilted.squaredNorm());
    k.slope = (scale + (last ? END : 0))*w2.cwiseProduct(k.error);
    if (last) cost += END*k.error.cwiseAbs2().dot(w2);
    k.slope.segment<24>(6) += scale*JOINT*JOINT*joint;
    k.slope.tail<24>() += scale*SPEED*SPEED*fast;
    k.slope.head<30>() += scale*(PLACE*PLACE*k.foot.transpose()*k.place + TILT*TILT*k.tilt.transpose()*k.tilted);
    k.slope.tail<30>() += scale*SLIP*SLIP*k.foot.transpose()*k.slip;
    out.cost += cost;
}

void Mpc::fly(int worker, const Pose& x, const Rate& v, const Path& center, const std::vector<Gains>& gains,
              const std::vector<Joints>* delta, double alpha, Trial& out) const {
    minisim::State state;
    minisim::Command cmd{};
    if (mini_) state=mini_state(x,v);
#ifndef CODEMIMIC_PORTABLE
    mjData* d=data_[worker].get();
    if (!mini_) {
        mj_resetData(m_,d);
        mju_copy(d->qpos,x.data(),31);
        mju_copy(d->qvel,v.data(),30);
    }
#endif
    out.cost = 0;
    out.flown = length_;
    const Joints limit = TORQUE*lim_.effort;
    for (int i = 0; i < int(steps_.size()); ++i) {
        Joints change;
        for (int j = 0; j < steps_[i]; ++j) {
            const int k = starts_[i] + j;
            auto& pose=out.path.x[k];
            auto& rate=out.path.v[k];
            if (mini_) {
                pose=Eigen::Map<const Eigen::Matrix<float,31,1>>(state.x).cast<double>();
                rate=Eigen::Map<const Eigen::Matrix<float,30,1>>(state.v).cast<double>();
            }
#ifndef CODEMIMIC_PORTABLE
            else {
                mj_step1(m_,d);
                pose=vec<31>(d->qpos);
                rate=vec<30>(d->qvel);
            }
#endif
            if (j == 0) {
                observe(worker, i, out);
                const Error& e = out.knots[i].error;
                if (std::abs(e[2]) > LOST_M || e.segment<2>(3).norm() > LOST_RAD) {
                    out.flown = k;
                    out.cost += LOST_COST*(length_ - k)*dt_/UNIT;
                    return;
                }
                Error off;
                difference(center.x[k],pose,off);
                off.head<2>().setZero();
                off.tail<30>() = rate - center.v[k];
                change.noalias() = -gains[i]*off;
                if (delta) change += alpha*(*delta)[i];
            }
            const Joints demand = center.u[k] + change - lim_.kp.cwiseProduct(pose.tail<24>() - center.x[k].tail<24>())
                                  - lim_.kd.cwiseProduct(rate.tail<24>() - center.v[k].tail<24>());
            out.path.u[k] = demand.cwiseMax(-limit).cwiseMin(limit);
            if (j == 0) {
                Knot& knot = out.knots[i];
                knot.torque = out.path.u[k];
                Joints r = Joints::Constant(EFFORT);
                for (int leg = 0; leg < 2; ++leg) {
                    r[4+6*leg] += ANKLE_PITCH*load_[i][leg];
                    r[5+6*leg] += ANKLE_ROLL*load_[i][leg];
                }
                out.cost += steps_[i]*dt_/UNIT*r.dot(knot.torque.cwiseAbs2());
            }
            if (mini_) {
                minisim::Contact load;
                for (int a=0;a<24;++a) cmd.tau[a]=out.path.u[k][a];
                minisim::step(state,cmd,load,dt_,TORQUE);
                out.path.load[k]=V2(load.normal[0],load.normal[1])/weight_;
            }
#ifndef CODEMIMIC_PORTABLE
            else {
                mju_copy(d->ctrl,out.path.u[k].data(),24);
                mj_step2(m_,d);
                out.path.load[k]=loads(d);
            }
#endif
        }
    }
}

// One Riccati sweep about best_: raw gains and torque changes at the knots.
bool Mpc::improve() {
    const double begin = omp_get_wtime();
    int n = 0;
    while (n < int(steps_.size()) && starts_[n] + steps_[n] <= best_.flown) ++n;
    if (n < 2) return false;
    auto& wild=wild_;
    cpu.parallel<CpuChain::Order::dynamic>(threads_, n, [&](int i) {
        const int k = starts_[i];
        if (!differences_ || mini_) {
            thread_local Linearization out;
            const int worker=omp_get_thread_num();
            if (mini_)
                mini_dynamics_[worker]->linearize(best_.path.x[k],best_.path.v[k],best_.path.u[k],lim_.kp,lim_.kd,out,steps_[i]);
#ifndef CODEMIMIC_PORTABLE
            else
                dynamics_[worker]->linearize(best_.path.x[k],best_.path.v[k],best_.path.u[k],lim_.kp,lim_.kd,out,steps_[i]);
#endif
            A_[i] = out.A;
            B_[i] = out.B;
            wild[i] = !A_[i].allFinite();
            return;
        }
#ifndef CODEMIMIC_PORTABLE
        mjData* d = data_[omp_get_thread_num()].get();
        mju_copy(d->qpos, best_.path.x[k].data(), 31);
        mju_copy(d->qvel, best_.path.v[k].data(), 30);
        mju_copy(d->ctrl, best_.path.u[k].data(), 24);
        mju_zero(d->qacc_warmstart, 30);
        mj_forward(m_, d);
        mjd_transitionFD(m_, d, 1e-6, 0, A_[i].data(), B_[i].data(), nullptr, nullptr);
        wild[i] = A_[i].cwiseAbs().maxCoeff() >= WILD;
#endif
    });
    if (std::all_of(wild.begin(), wild.begin()+n, [](char c) { return c; })) return false;
    for (int i = 0; i < n; ++i) {  // The derivative across a contact change is an impulse over epsilon: take the nearest smooth one.
        if (!wild[i]) continue;
        for (int off = 1; off < n; ++off) {
            const int j = i-off >= 0 && !wild[i-off] ? i-off : i+off;
            if (j < n && !wild[j]) { A_[i] = A_[j]; B_[i] = B_[j]; break; }
        }
    }
    cpu.parallel<CpuChain::Order::blocks>(threads_, n, [&](int i) {
        auto &a = A_[i];
        auto &b = B_[i];
        if (differences_ && !mini_) {
            a.middleCols<24>(6).noalias() -= b*lim_.kp.asDiagonal();
            a.rightCols<24>().noalias() -= b*lim_.kd.asDiagonal();
            for (int s = 1; s < steps_[i]; s *= 2) {
                b += (a*b).eval();
                a = (a*a).eval();
            }
        }
        a.leftCols<2>().setZero();  // Horizontal position has no effect on the motion.
        a(0,0) = a(1,1) = 1;
    });
    const double derived = omp_get_wtime();
    spent_[1] += 1e3*(derived - begin);
    const Error w2 = weights().array().square();
    Mat<60,60> P = (END*w2).asDiagonal();
    Error p = Error::Zero();
    auto& steep=steep_;
    for (int i = n-1; i >= 0; --i) {
        const auto &a = A_[i];
        const auto &b = B_[i];
        const Knot& k = best_.knots[i];
        const double scale = steps_[i]*dt_/UNIT;
        Joints r = Joints::Constant(EFFORT);
        for (int leg = 0; leg < 2; ++leg) {
            r[4+6*leg] += ANKLE_PITCH*load_[i][leg];
            r[5+6*leg] += ANKLE_ROLL*load_[i][leg];
        }
        Mat<24,60> h, cross;
        h.noalias() = b.transpose()*P;
        Eigen::Matrix<double,24,24> s = h*b;
        s.diagonal() += scale*(r + Joints::Ones());
        cross.noalias() = h*a;
        Eigen::LLT<Eigen::Matrix<double,24,24>> factor(s);
        raw_[i] = factor.solve(cross);
        delta_[i] = -factor.solve(b.transpose()*p + scale*r.cwiseProduct(k.torque));
        p = (k.slope + a.transpose()*p + cross.transpose()*delta_[i]).eval();
        Mat<60,60> pa;
        pa.noalias() = P*a;
        P.noalias() = a.transpose()*pa;
        P.noalias() -= cross.transpose()*raw_[i];
        P.diagonal() += scale*w2;
        P.diagonal().segment<24>(6) += scale*k.near;
        P.diagonal().tail<24>() += scale*k.fast;
        P.topLeftCorner<30,30>().noalias() += scale*PLACE*PLACE*k.foot.transpose()*k.foot;
        P.topLeftCorner<30,30>().noalias() += scale*TILT*TILT*k.tilt.transpose()*k.tilt;
        P.bottomRightCorner<30,30>().noalias() += scale*SLIP*SLIP*k.foot.transpose()*k.foot;
        P = (0.5*(P + P.transpose())).eval();
        steep[i] = raw_[i].cwiseAbs().maxCoeff() > STEEP;
        delta_[i] = delta_[i].cwiseMax(-10).cwiseMin(10);
    }
    if (std::all_of(steep.begin(), steep.begin()+n, [](char c) { return c; })) return false;
    for (int i = 0; i < n; ++i) {
        if (!steep[i]) continue;
        for (int off = 1; off < n; ++off) {
            const int j = i-off >= 0 && !steep[i-off] ? i-off : i+off;
            if (j < n && !steep[j]) { raw_[i] = raw_[j]; break; }
        }
    }
    for (int i = n; i < int(steps_.size()); ++i) { raw_[i] = raw_[n-1]; delta_[i].setZero(); }
    smooth(raw_, gains_, starts_, steps_, 0.012/dt_);
    smooth(delta_, change_, starts_, steps_, 0.016/dt_);
    spent_[2] += 1e3*(omp_get_wtime() - derived);
    return true;
}

std::array<double,2> Mpc::solve(const Pose& x, const Rate& v, const Path& reference, const std::vector<V2>& load,
                                int elapsed, int iterations) {
    if (int(reference.x.size()) < length_ || int(load.size()) < length_ + lead_)
        throw std::invalid_argument("The reference is shorter than the horizon");
    cpu.reset();
    double clock = omp_get_wtime();
    spent_.fill(0);
    double off = std::remainder(yaw(x.segment<4>(3)) - yaw(reference.x[0].segment<4>(3)), 2*M_PI);
    off -= std::clamp(off, -HEADING, HEADING);
    const Quat heading = turn(off);
    const Mat<3,3> r = rotation(heading);
    for (int k = 0; k < length_; ++k) {
        target_.x[k] = reference.x[k];
        target_.v[k] = reference.v[k];
        target_.u[k] = reference.u[k];
        target_.x[k].head<3>() = r*(reference.x[k].head<3>() - reference.x[0].head<3>()) + V3(x[0], x[1], reference.x[0][2]);
        target_.x[k].segment<4>(3) = product(heading, reference.x[k].segment<4>(3));
        target_.v[k].head<3>() = r*reference.v[k].head<3>();
    }
    describe(target_, load);

    Path& center=center_;
    const bool warm = elapsed >= 0;
    if (warm) {
        center=target_;
        for (int i = 0, j = 0; i < int(steps_.size()); ++i) {
            while (j + 1 < int(steps_.size()) && starts_[j+1] <= starts_[i] + elapsed) ++j;
            if (j!=i) gains_[i] = gains_[j];
        }
        const int known = std::min(length_, best_.flown - elapsed);
        for (int k = 0; k < known; ++k) {
            center.x[k] = best_.path.x[k+elapsed];
            center.v[k] = best_.path.v[k+elapsed];
            center.u[k] = best_.path.u[k+elapsed];
        }
    }
    const int starts = warm ? 2 : 1;
    cpu.parallel<CpuChain::Order::round_robin>(std::min(threads_, starts), starts, [&](int i) {
        fly(i, x, v, i == 0 && warm ? center : target_, gains_, nullptr, 0, trials_[i]);
    });
    std::swap(best_, trials_[starts == 2 && trials_[1].cost < trials_[0].cost ? 1 : 0]);
    const double first = best_.cost;
    spent_[0] = 1e3*(omp_get_wtime() - clock);
    for (int it = 0; it < iterations; ++it) {
        if (!improve()) break;
        center = best_.path;
        for (int k = best_.flown; k < length_; ++k) {
            center.x[k] = target_.x[k];
            center.v[k] = target_.v[k];
            center.u[k] = target_.u[k];
        }
        clock = omp_get_wtime();
        const int count = std::size(ALPHAS);
        cpu.parallel<CpuChain::Order::round_robin>(std::min(threads_, count), count, [&](int i) {
            fly(i, x, v, center, gains_, &change_, ALPHAS[i], trials_[i]);
        });
        spent_[3] += 1e3*(omp_get_wtime() - clock);
        const auto better = std::min_element(trials_.begin(), trials_.end(), [](auto& a, auto& b) { return a.cost < b.cost; });
        if (better->cost >= best_.cost) break;
        std::swap(best_, *better);
    }
    for (int k = best_.flown; k < length_; ++k) {
        best_.path.x[k] = target_.x[k];
        best_.path.v[k] = target_.v[k];
        best_.path.u[k] = target_.u[k];
        best_.path.load[k] = load[k];
    }
    return {first, best_.cost};
}

void Mpc::write(double time, Trajectory& out) const {
    if (length_ != Trajectory::STEPS || int(steps_.size()) != Trajectory::KNOTS || dt_ != Trajectory::DT)
        throw std::logic_error("This horizon does not fit a Trajectory");
    out.time = time;
    std::copy(best_.path.x.begin(), best_.path.x.end(), out.x.begin());
    std::copy(best_.path.v.begin(), best_.path.v.end(), out.v.begin());
    std::copy(best_.path.u.begin(), best_.path.u.end(), out.u.begin());
    std::copy(best_.path.load.begin(), best_.path.load.end(), out.load.begin());
    std::copy(gains_.begin(), gains_.end(), out.gains.begin());
    std::copy(starts_.begin(), starts_.end(), out.starts.begin());
}
}  // namespace codemimic::online
