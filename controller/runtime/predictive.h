#pragma once

#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "online/planner.h"
#include "tracking.h"
#include "worker.h"

namespace rt {
class Predictive {
    online::Planner planner;
    unsigned short_paths = 0;
    // A single outstanding correction. Only this thread samples active;
    // the reference worker only writes next. Exchange vectors, not their data.
    online::Planner::Window active, next;
    Window raw;
    std::mutex mutex;
    std::condition_variable changed;
    std::exception_ptr failure;
    bool ready = false, pending = false, finished = false, stopping = false;
    bool virtual_time;
    const int iterations, charge_fd;
    double reference_delay = 0;
    double requested = 0, available = 0, charge = 0;
    std::thread correction;

    void work(Scheduling cpu) {
        std::unique_lock<std::mutex> lock(mutex);
        try {
            if (!cpu.apply()) throw std::runtime_error("reference scheduling");
            ready = true;
            changed.notify_one();
            for (;;) {
                changed.wait(lock, [&] { return stopping || pending; });
                if (stopping) return;
                lock.unlock();
                const double wall = now(), cpu = online::thread_cpu();
                planner.correct(raw, requested, next);
                const double cost = online::thread_cpu()-cpu;
                ref_wall.record(now()-wall, online::Planner::REFERENCE_PERIOD);
                ref_cpu.record(cost, online::Planner::REFERENCE_PERIOD);
                lock.lock();
                const double delay = charge_fd >= 0 ? reference_delay : cost + HANDOVER;
                ref_charge.record(delay, online::Planner::REFERENCE_PERIOD);
                available = requested + delay;
                finished = true;
                pending = false;
                changed.notify_one();
            }
        } catch (...) {
            if (!lock.owns_lock()) lock.lock();
            failure = std::current_exception();
            changed.notify_one();
        }
    }

    // Only startup, shutdown and the virtual-time driver synchronize. The
    // solver itself never joins the work it just scheduled for the next plan.
public:
    static constexpr double HANDOVER = .0001; // median wakeups 0.096 and 0.107 ms on the workstation
    Timing<100> ref_cpu, ref_wall, ref_charge, plan_cpu;
    bool stale = false;
    double oldest = 0;

    void synchronize() {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [&] { return (ready && !pending) || failure; });
        if (failure) std::rethrow_exception(failure);
    }
    double cost() const { return charge; }
    using Feedback = Tracking;
    using Solution = online::Trajectory;

    Predictive(int workers, const Options& cfg)
        : planner(mpc_limits(), workers), virtual_time(cfg.virtual_time), iterations(cfg.iterations),
          charge_fd(cfg.charge_fd), correction(&Predictive::work, this, cfg.correction) {}
    ~Predictive() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        changed.notify_one();
        correction.join();
    }
    void reset() {
        synchronize();
        active = {};
        next = {};
        finished = stale = false;
        oldest = 0;
        planner.reset();
        planner.cpu().enabled = virtual_time;
    }
    bool plan(const Request& input, Solution& out) {
        // The virtual driver supplies only release delays in microseconds.
        uint32_t draw[2]{};
        if (charge_fd >= 0 && (read(charge_fd, draw, sizeof draw) != sizeof draw || !draw[0] || !draw[1]))
            throw std::runtime_error("missing reference/solver latency pair");
        const double begin = virtual_time ? online::thread_cpu() : 0;
        const auto& s = input.state;
        if (active.x.empty()) {
            // The first solve alone depends on a new correction. Do it inline
            // so both CPU costs are in the same serial chain.
            const double wall = now(), cpu = online::thread_cpu();
            planner.correct(input.window, input.start, active);
            const double cost = online::thread_cpu()-cpu;
            ref_cpu.record(cost, online::Planner::REFERENCE_PERIOD);
            ref_charge.record(charge_fd >= 0 ? draw[0]*1e-6 : cost, online::Planner::REFERENCE_PERIOD);
            ref_wall.record(now()-wall, online::Planner::REFERENCE_PERIOD);
        } else {
            std::unique_lock<std::mutex> lock(mutex, std::try_to_lock);
            if (lock) {
                if (failure) std::rethrow_exception(failure);
                if (finished && (!virtual_time || input.start+1e-9 >= available)) {
                    std::swap(active, next);
                    finished = false;
                }
                if (!pending && !finished && input.start-active.time >= online::Planner::REFERENCE_PERIOD-1e-6) {
                    std::memcpy(raw, input.window, sizeof raw);
                    requested = input.start;
                    reference_delay = draw[0]*1e-6;
                    pending = true;
                    changed.notify_one();
                }
            }
        }
        oldest = std::max(oldest, input.start-active.time);
        if (oldest > .12+1e-9) {
            stale = true;
            return false;
        }
        planner.sample(s.time, active);
        // A predicted fall shortens the optimized path, but the remainder still
        // contains usable targets. Only actual sensor faults stop the runtime.
        if (!planner.optimize(Eigen::Map<const codemimic::Pose>(s.x), Eigen::Map<const online::Velocity>(s.v),
                              s.time, out, iterations)) ++short_paths;
        if (virtual_time) {
            const double measured = planner.cpu().elapsed(online::thread_cpu()-begin) + HANDOVER;
            plan_cpu.record(measured, input.stride*.020);
            charge = charge_fd >= 0 ? draw[1]*1e-6 : measured;
        }
        return true;
    }
    unsigned shortened() const { return short_paths; }
};
} // namespace rt
