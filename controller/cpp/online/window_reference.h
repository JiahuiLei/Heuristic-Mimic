#pragma once

#include "mpc.h"

namespace codemimic::online {
// Turns the next 0.9 s of a retargeted clip into a motion the robot can do: loaded soles flat on the floor, pelvis path and
// footholds moved until the contact forces fit under the soles, ballistic flight, torques and foot loads.
// C++ version of WindowReference in src/codemimic/flight_reference.py; the equations are explained there.
class WindowReference {
public:
    static constexpr double DT = 0.008;
    static constexpr int PAST = 25, FUTURE = 113, POSES = 46;
    static constexpr double POSE_DT = 0.02;

    explicit WindowReference(const Limits& limits);
    ~WindowReference();
    void reset();
    // poses: the present one and the next 45 of the clip at 50 Hz, xyz, wxyz, joints. ahead: knots since the last call.
    // offset: s from the present pose to the first knot of the result. The moves up to now are final.
    // The result holds FUTURE knots from now on.
    void advance(const double (*poses)[31], int ahead, double offset = 0);
    const std::vector<Pose>& x() const;
    const std::vector<Rate>& v() const;
    const std::vector<Joints>& u() const;
    const std::vector<V2>& load() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace codemimic::online
