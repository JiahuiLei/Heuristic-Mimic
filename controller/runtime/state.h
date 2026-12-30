#pragma once

#include "io.h"

namespace rt {
struct State {
    double x[31]{}, v[30]{}, time = 0;
};

struct Request {
    State state;
    Window window;
    double start, deadline;
    Command previous, held;
    int stride = 1;
};

class Estimator {
    codemimic::PelvisFilter filter;
    double c = 1, s = 0;
    static double yaw(const double* q) {
        return std::atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]*q[2]+q[3]*q[3]));
    }
public:
    State state;
    Packet last{};
    int64_t seq = -1;
    double sent = 0;
    int packets = 0, lost = 0;

    const char* drain(IO& io, const double* reference, double epoch, int64_t through = -1) {
        for (int n = 0; n < 64; ++n) {
            if (through >= 0 && seq == through) return nullptr;
            Reading packet;
            auto status = io.read(packet);
            if (status == IO::Status::empty) break;
            if (status == IO::Status::error || packet.seq < 0 || !std::isfinite(packet.sent) || packet.sent > now())
                return "invalid_sensor_packet";
            if (through >= 0 && (packet.seq != seq+1 || std::abs(packet.sent-.002*packet.seq) > 1e-8))
                return "virtual_sensor_sequence";
            if (packet.seq <= seq) continue;
            const auto& raw = packet.sensors;
            if (const char* error = check(raw)) return error;
            last = raw;
            if (seq < 0) {
                const double angle = .5*(yaw(reference+3)-yaw(raw.quat));
                c = std::cos(angle);
                s = std::sin(angle);
                std::copy_n(reference, 2, state.x);
            }
            const auto* q = raw.quat;
            last.quat[0] = c*q[0]-s*q[3];
            last.quat[1] = c*q[1]-s*q[2];
            last.quat[2] = c*q[2]+s*q[1];
            last.quat[3] = c*q[3]+s*q[0];
            if (seq < 0) filter.reset(last);
            else if (packet.seq-seq > 10 || packet.sent < sent) return "stale_sensors";
            const int count = seq < 0 ? 1 : int(packet.seq-seq);
            lost += count-1;
            const double dt = count*.002;
            const auto& est = filter.update(last, dt);
            for (int j = 0; j < 2; ++j) state.x[j] += dt*est.velocity[j];
            state.x[2] = est.height;
            std::copy_n(est.quat, 4, state.x+3);
            std::copy_n(last.q, 24, state.x+7);
            std::copy_n(est.velocity, 3, state.v);
            std::copy_n(last.gyro, 3, state.v+3);
            std::copy_n(last.dq, 24, state.v+6);
            for (double x : state.x) if (!std::isfinite(x)) return "invalid_estimate";
            for (double v : state.v) if (!std::isfinite(v)) return "invalid_estimate";
            seq = packet.seq;
            sent = packet.sent;
            state.time = std::max(0., sent-epoch);
            ++packets;
        }
        if (through >= 0) return "missing_virtual_sensor";
        return now()-sent > .020 ? "stale_sensors" : nullptr;
    }
};
} // namespace rt
