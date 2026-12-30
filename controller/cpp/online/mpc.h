#pragma once

#include "controller.h"
#include "cpu_chain.h"
#include "dynamics.h"

namespace codemimic::online {
using Rate = Velocity;
using Gains = Gain;
using FootMap = Mat<6,30>;  // world velocity of both soles by the generalized velocity
using TiltMap = Mat<4,30>;  // world tilt of both soles about x and y

// A motion sampled at every physics step.
struct Path {
    std::vector<Pose> x;
    std::vector<Rate> v;
    std::vector<Joints> u;  // applied torque, PD included
    std::vector<V2> load;  // vertical floor force per foot over the weight
    void resize(int n) { x.resize(n); v.resize(n); u.resize(n); load.resize(n); }
};

struct Limits { Joints lower, upper, effort, speed, kp, kd; Mat<2,2> ankle_faces; };

// Receding-horizon iLQR from the measured state. The path has every physics step; costs, derivatives and gains exist at
// knots, which may grow along the horizon. The horizontal position is free: only its velocity follows the reference.
class Mpc {
public:
    // steps: physics steps of each knot, powers of two. The model is borrowed and must outlive this object.
#ifdef CODEMIMIC_PORTABLE
    Mpc(double timestep, const Limits& limits, std::vector<int> steps, int threads);
#else
    Mpc(const mjModel* model, const Limits& limits, std::vector<int> steps, int threads);
    void use_minisim(bool on) { mini_ = on; }
    void use_differences(bool on) { differences_ = on; }
#endif

    // reference holds length() steps, load (share of the weight per foot) length()+lead() steps.
    // elapsed: physics steps since the last solution, or -1 to start from the reference. Returns the cost before and after.
    std::array<double,2> solve(const Pose& x, const Rate& v, const Path& reference, const std::vector<V2>& load,
                               int elapsed, int iterations);

    int length() const { return length_; }
    int lead() const { return lead_; }
    const Path& path() const { return best_.path; }
    const std::vector<Gains>& gains() const { return gains_; }
    const std::vector<int>& starts() const { return starts_; }
    // ms spent in the last solve: first rollouts, derivatives, Riccati, candidate rollouts.
    const std::array<double,4>& spent() const { return spent_; }
    CpuChain cpu;
    // The solution for the 250 Hz thread; time is the instant of its first step. Needs the knots and the step of Trajectory.
    void write(double time, Trajectory& out) const;
    int flown() const { return best_.flown; }  // steps before the predicted fall

private:
    struct Knot {
        Error error, slope;
        FootMap foot;
        TiltMap tilt;
        Joints torque, near, fast;  // near, fast: cost curvature of the active joint and speed limits
        Vec<4> tilted;
        Vec<6> place, slip;
    };
    struct Trial { Path path; std::vector<Knot> knots; double cost = 1e30; int flown = 0; };

    void describe(const Path& reference, const std::vector<V2>& load);
    void soles(int worker, const Pose& q, Vec<6>& place, Vec<4>& normal,
               FootMap& jac, TiltMap& tilt, bool prepared) const;
    void observe(int worker, int i, Trial& out) const;
    void fly(int worker, const Pose& x, const Rate& v, const Path& center, const std::vector<Gains>& gains,
             const std::vector<Joints>* delta, double alpha, Trial& out) const;
    bool improve();

#ifndef CODEMIMIC_PORTABLE
    V2 loads(const mjData* d) const;
    const mjModel* m_;
    int feet_[2];
    bool mini_ = false, differences_ = false;
    std::vector<std::unique_ptr<Dynamics>> dynamics_;
    std::vector<Data> data_;
#else
    static constexpr bool mini_ = true, differences_ = false;
#endif
    double dt_;
    Limits lim_;
    std::vector<int> steps_, starts_;
    int length_, lead_, threads_;
    double weight_;
    std::vector<std::unique_ptr<MiniDynamics>> mini_dynamics_;
    Path target_, center_;
    std::vector<char> wild_, steep_;
    std::vector<Vec<6>> place_, slip_;
    std::vector<Vec<4>> normal_;
    std::vector<V2> load_, bearing_;
    std::vector<Mat<60,60>> A_;
    std::vector<Mat<60,24>> B_;
    std::vector<Gains> gains_, raw_;
    std::vector<Joints> delta_, change_;
    std::array<double,4> spent_{};
    Trial best_;
    std::vector<Trial> trials_;
};
}  // namespace codemimic::online
