#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <poll.h>
#include <sys/socket.h>
#include <time.h>

#include "minisim/r1.hpp"

namespace rt {
inline double now() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

using Pose = double[31];
using Window = Pose[46];

// Connected localhost datagrams, as in codemimic.live. A row can only enter
// the window at its release slot, regardless of sender or receiver jitter.
class Reference {
    struct Header { int64_t slot; double epoch; };
    struct Initial { Header header; Window poses; };
    struct Update { Header header; Pose pose; };
    static_assert(sizeof(Initial) == 16 + sizeof(Window) && sizeof(Update) == 264);
    int fd;
    Window ring{};
    Pose stance{};
    Update next{};
    ssize_t bytes = 0;
    int64_t slot = 0, received = 0;

public:
    // Corruption bounds on 20 ms samples, not the motor speed limit.
    static bool valid(Pose& p, const double* previous) {
        for (double x : p) if (!std::isfinite(x)) return false;
        double norm = 0, dot = 0;
        for (int i = 3; i < 7; ++i) {
            norm += p[i] * p[i];
            if (previous) dot += previous[i] * p[i];
        }
        if (std::abs(norm - 1) > .02) return false;
        const double scale = (dot < 0 ? -1. : 1.) / std::sqrt(norm);
        for (int i = 3; i < 7; ++i) p[i] *= scale;
        for (int j = 0; j < 24; ++j) {
            const auto& m = minisim::detail::links[j+1];
            if (p[j+7] < m.lower-.1 || p[j+7] > m.upper+.1) return false;
            if (previous && std::abs(p[j+7]-previous[j+7]) > 100.*.020) return false;
        }
        if (previous) {
            const double dx = p[0]-previous[0], dy = p[1]-previous[1], dz = p[2]-previous[2];
            if (dx*dx+dy*dy+dz*dz > .3*.3 || dot*scale < std::cos(1.0/2)) return false;
        }
        return true;
    }

    explicit Reference(int descriptor) : fd(descriptor) {}
    double epoch = 0;
    int held = 0, late = 0;
    int64_t end_slot = -1;
    int landing_slots = 0;

    bool start(bool virtual_time = false) {
        pollfd input{fd, POLLIN, 0};
        Initial packet;
        if (send(fd, "G", 1, MSG_DONTWAIT | MSG_NOSIGNAL) != 1 || poll(&input, 1, 100) != 1 ||
            recv(fd, &packet, sizeof packet, MSG_DONTWAIT | MSG_TRUNC) != sizeof packet) return false;
        epoch = packet.header.epoch;
        const double age = now() - epoch;
        if (packet.header.slot || !std::isfinite(age) || (virtual_time ? epoch != 0 : age < 0 || age > .1))
            return false;
        for (int i = 0; i < 46; ++i)
            if (!valid(packet.poses[i], i ? packet.poses[i-1] : nullptr)) return false;
        std::memcpy(ring, packet.poses, sizeof ring);
        std::memcpy(stance, ring[0], sizeof stance);
        return true;
    }

    // Returns a terminal reason or nullptr. Never let a backlog delay the tick.
    const char* advance(int64_t due) {
        if (end_slot >= 0) {
            // Legacy senders may keep writing after EOF. Drain without
            // blocking the tick or accepting another motion.
            for (int n = 0; n < 16; ++n)
                if (recv(fd, &next, sizeof next, MSG_DONTWAIT | MSG_TRUNC) <= 0) break;
            while (slot < due) extend();
            return nullptr;
        }
        if (due - slot > 5) return "stale_reference";
        for (int n = 0; n < 16; ++n) {
            if (!bytes) {
                bytes = recv(fd, &next, sizeof next, MSG_DONTWAIT | MSG_TRUNC);
                if (bytes < 0 && errno == EAGAIN) { bytes = 0; break; }
                if ((bytes != sizeof(Header) && bytes != sizeof(Update)) || next.header.epoch != epoch)
                    return "invalid_reference";
            }
            if (next.header.slot > due) break;
            if (bytes == sizeof(Header)) {
                finish(due);
                return nullptr;
            }
            bytes = 0;
            if (next.header.slot <= slot) { ++late; continue; }
            while (slot + 1 < next.header.slot) repeat();
            if (!valid(next.pose, ring[(slot+45)%46])) return "invalid_reference";
            std::memcpy(ring[slot%46], next.pose, sizeof(Pose));
            received = ++slot;
        }
        while (slot < due) repeat();
        return slot - received >= 5 ? "stale_reference" : nullptr;
    }

    const double* current() const { return ring[slot%46]; }
    void snapshot(Window& out) const {
        const int first = slot%46;
        std::memcpy(out, ring + first, (46-first)*sizeof(Pose));
        std::memcpy(out + 46-first, ring, first*sizeof(Pose));
    }

private:
    void finish(int64_t due) {
        // Only EOF permits adding frames. Keep a planted finish; for a
        // lifted foot, return the legs to the initial standing posture.
        Pose last;
        std::memcpy(last, ring[(slot+45)%46], sizeof last);
        minisim::State state{};
        std::copy_n(last, 31, state.x);
        minisim::FeetOut feet;
        minisim::feet(state, feet);
        const double h0 = feet.pos[0][2], h1 = feet.pos[1][2];
        if (std::abs(h0-h1) > .02 || std::max(h0,h1) > .035) landing_slots = 30;
        end_slot = slot = due;
        const double yaw = .5*std::atan2(2*(last[3]*last[6]+last[4]*last[5]),
                                        1-2*(last[5]*last[5]+last[6]*last[6]));
        const double sign = std::copysign(1., last[3]*std::cos(yaw)+last[6]*std::sin(yaw));
        stance[3] = sign*std::cos(yaw);
        stance[4] = stance[5] = 0;
        stance[6] = sign*std::sin(yaw);
        for (int i = 0; i < 46; ++i) {
            auto& pose = ring[(slot+i)%46];
            std::memcpy(pose, last, sizeof last);
            if (!landing_slots) continue;
            const double u = std::min(1., double(i)/landing_slots);
            const double blend = u*u*(3-2*u);
            for (int k = 2; k < 19; ++k) pose[k] += blend*(stance[k]-last[k]);
            double norm = 0;
            for (int k = 3; k < 7; ++k) norm += pose[k]*pose[k];
            const double scale = 1/std::sqrt(norm);
            for (int k = 3; k < 7; ++k) pose[k] *= scale;
        }
    }

    void extend() {
        std::memcpy(ring[slot%46], ring[(slot+45)%46], sizeof(Pose));
        ++slot;
    }

    void repeat() {
        extend();
        ++held;
    }
};
} // namespace rt
