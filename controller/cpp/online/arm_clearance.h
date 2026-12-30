#pragma once

#include "mpc.h"

namespace codemimic::online {
// Moves the arms of a motion out of the body. Retargeted hands go through hips and thighs; a planner that does not know this
// contact presses against it until the elbow reaches its torque limit. The body is a set of convex pieces between 26 planes,
// the forearms are spheres (body_shape.inc, within 5 mm of the robot's hulls).
class ArmClearance {
public:
    using Arms = Vec<10>;  // the last ten joints: left and right shoulder pitch, roll, yaw, elbow, wrist
    explicit ArmClearance(const Limits& limits);
    // Improves shift, what has to be added to the arm joints of the poses x (125 Hz), by a fixed number of passes. The first
    // `fixed` poses are executed and keep theirs. The motion comes in overlapping windows, so every pose is improved many times.
    void improve(const std::vector<Pose>& x, int fixed, int passes, std::vector<Arms>& shift);

private:
    struct Frame { Mat<3,3> r; V3 p, axis; };
    struct Arm {
        Frame f[5];
        Mat<5,5> h;
        Vec<5> g;
        bool close;
        void push(int link, const V3& p, const V3& normal, double missing);
    };
    struct Part { int link, from, to; V3 center; double radius; };  // the pieces of one link and a sphere around them
    struct Row {
        std::array<Frame,15> body;  // pelvis, legs, torso
        std::array<Arm,2> arm;
        std::array<V3,20> ball;
    };
    static Frame attach(const Frame& parent, int link, double q);

    Arms low_, high_;
    std::vector<Part> parts_;
    std::vector<Row> rows_;
    std::vector<std::array<double,26>> along_;  // one sphere's center along the planes' normals
    std::vector<char> near_;
    std::vector<Arms> change_, wide_;
};
}  // namespace codemimic::online
