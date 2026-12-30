#pragma once

#include <cfloat>
#include <unistd.h>

#include "minisim/r1.hpp"
#include "pelvis_filter.h"
#include "reference.h"

namespace rt {
using codemimic::Packet;
using minisim::Command;

struct Reading { int64_t seq; double sent; Packet sensors; };
struct Output { int64_t tick; double sent; Command command; };
static_assert(sizeof(Reading) == 16 + 82*8 && sizeof(Output) == 16 + 120*4);

struct IO {
    double waiting = 0;  // virtual sensor barrier; excluded from controller cost
    enum class Status { packet, empty, error };
    virtual Status read(Reading& packet) = 0;
    virtual bool write(const Output& out) = 0;
    virtual ~IO() = default;
};

class Simulation final : public IO {
    int fd;
    bool blocking;
public:
    explicit Simulation(int fd, bool virtual_time) : fd(fd), blocking(virtual_time) {}
    Status read(Reading& packet) override {
        if (blocking) {
            const double begin = now();
            pollfd input{fd, POLLIN, 0};
            if (poll(&input, 1, 1000) != 1) return Status::error;
            waiting += now()-begin;
        }
        const auto n = recv(fd, &packet, sizeof packet, MSG_DONTWAIT | MSG_TRUNC);
        if (n < 0 && errno == EAGAIN) return Status::empty;
        return n == sizeof packet ? Status::packet : Status::error;
    }
    bool write(const Output& out) override {
        if (send(fd, &out, sizeof out, MSG_DONTWAIT | MSG_NOSIGNAL) != sizeof out) return false;
        if (out.tick < 0) {
            // A final sensor packet can cross the damping command in flight.
            // Keep the socket alive until the simulator has consumed that command.
            const double until = now()+.1;
            pollfd input{fd, POLLIN, 0};
            while (now() < until) {
                char ack;
                if (poll(&input, 1, 5) < 0) break;
                if (input.revents & (POLLHUP | POLLERR | POLLNVAL)) break;
                if (input.revents & POLLIN && recv(fd, &ack, 1, MSG_DONTWAIT | MSG_TRUNC) == 1 && ack == 'D') break;
            }
        }
        return true;
    }
};

inline constexpr double home[] = {-.1,0,0,.3,-.2,0, -.1,0,0,.3,-.2,0, 0,0, .35,.18,0,.87,0, .35,-.18,0,.87,0};
inline constexpr double speed[] = {18.8,18.8,18.8,18.8,30,30, 18.8,18.8,18.8,18.8,30,30,
                                   18.8,18.7, 18.7,18.7,33.4,33.4,33.4, 18.7,18.7,33.4,33.4,33.4};

inline bool wrist(int j) { return j >= 14 && (j-14)%5 >= 2; }
inline float kp(int j) { return wrist(j) ? 40 : (j >= 14 || (j < 12 && j%6 >= 4)) ? 80 : 200; }
inline float kd(int j) { return wrist(j) ? 2.5f : 5.f; }

inline Command hold(const double* q) {
    Command command{};
    for (int j = 0; j < 24; ++j) {
        command.q[j] = q[j];
        command.kp[j] = kp(j);
        command.kd[j] = kd(j);
    }
    return command;
}

// A dry logger has no actuator endpoint. Feed stationary telemetry, not the reference.
class Dry final : public IO {
    int fd;
    int64_t seq = 0;
    double next = 0;
public:
    explicit Dry(int fd) : fd(fd) {}
    Status read(Reading& packet) override {
        double t = now();
        if (next == 0) next = t;
        if (next > t) return Status::empty;
        packet = Reading{seq++, next, {}};
        next += .002;
        std::copy_n(home, 24, packet.sensors.q);
        packet.sensors.quat[0] = 1;
        packet.sensors.accel[2] = 9.81;
        return Status::packet;
    }
    bool write(const Output& out) override { return ::write(fd, &out, sizeof out) == sizeof out; }
};

inline bool excess_tilt(const double* measured, const double* reference) {
    const auto tilt = [](const double* q) {
        return std::acos(std::clamp(1-2*(q[1]*q[1]+q[2]*q[2]), -1., 1.));
    };
    return tilt(measured) > tilt(reference)+.5;
}

// Reject an obsolete result before installing it. After installation, the
// timeout measures how long the tracker has gone without a fresh result.
inline bool expired(double now, double since, int stride) {
    return now-since > std::max(.12, .060*stride)+1e-9;
}

inline const char* check(const Packet& s) {
    for (int j = 0; j < 24; ++j) {
        const auto& motor = minisim::detail::links[j+1];
        if (!std::isfinite(s.q[j]) || !std::isfinite(s.dq[j]) || !std::isfinite(s.tau[j])) return "invalid_motor";
        if (s.q[j] < motor.lower-.05 || s.q[j] > motor.upper+.05) return "joint_range";
        if (std::abs(s.dq[j]) > std::max(speed[j], double(float(speed[j])))) return "motor_speed";
        if (std::abs(s.tau[j]) > motor.torque) return "motor_torque";
    }
    for (int j = 0; j < 3; ++j)
        if (!std::isfinite(s.gyro[j]) || !std::isfinite(s.accel[j])) return "invalid_imu";
    double norm = 0;
    for (double x : s.quat) norm += x*x;
    if (!std::isfinite(norm) || std::abs(std::sqrt(norm)-1) > .01) return "invalid_imu";
    if (1-2*(s.quat[1]*s.quat[1]+s.quat[2]*s.quat[2]) < std::cos(2.2)) return "imu_tilt";
    return nullptr;
}

// Same per-motor budget as the judge wire limiter, including telemetry headroom.
inline bool limit(Command& cmd, const Packet& s) {
    for (int j = 0; j < 24; ++j) {
        const auto& motor = minisim::detail::links[j+1];
        for (float value : {cmd.q[j], cmd.dq[j], cmd.tau[j], cmd.kp[j], cmd.kd[j]})
            if (!std::isfinite(value)) return false;
        if (cmd.kp[j] < 0 || cmd.kd[j] < 0) return false;
        cmd.q[j] = std::clamp(cmd.q[j], motor.lower, motor.upper);
        float v = float(speed[j]);
        if (v > speed[j]) v = std::nextafter(v, 0.f);
        cmd.dq[j] = std::clamp(cmd.dq[j], -v, v);
        double demand = std::abs(cmd.tau[j]) + std::abs(cmd.kp[j]*(cmd.q[j]-s.q[j]))
                                            + std::abs(cmd.kd[j]*(cmd.dq[j]-s.dq[j]));
        double budget = (motor.torque-1.5)*(1-8*FLT_EPSILON);
        if (demand > budget) {
            const double ratio = budget/demand;
            cmd.tau[j] *= ratio;
            cmd.kp[j] *= ratio;
            cmd.kd[j] *= ratio;
        }
    }
    return true;
}
} // namespace rt
