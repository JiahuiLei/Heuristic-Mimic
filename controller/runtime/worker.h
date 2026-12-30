#pragma once

#include <atomic>
#include <memory>
#include <omp.h>
#include <pthread.h>
#include <sys/eventfd.h>
#include <thread>

#include "state.h"

namespace rt {
struct Scheduling {
    cpu_set_t cpus{};
    int priority = 0;

    bool apply() const {
        if (CPU_COUNT(&cpus) && pthread_setaffinity_np(pthread_self(), sizeof cpus, &cpus)) return false;
        sched_param p{};
        p.sched_priority = priority;
        return !priority || !pthread_setschedparam(pthread_self(), SCHED_FIFO, &p);
    }
};

struct Options {
    Scheduling tick, plan, correction;
    int workers = 4, budget = 512, rounds = 4, reference = -1, simulation = -1;
    int stride = 1, iterations = 0, charge_fd = -1;
    bool virtual_time = false;
    const char* log = nullptr;
    const char* planner = "search";
};

// One producer and one consumer. Each owns a private slot; the third is
// exchanged atomically. Unread results are superseded, never queued.
template<class T> class Latest {
    static constexpr unsigned fresh = 4;
    T slots[3]{};
    std::atomic<unsigned> middle{2};
    unsigned writer = 0, reader = 1;
public:
    T& write() { return slots[writer]; }
    void publish() { writer = middle.exchange(writer | fresh, std::memory_order_acq_rel) & ~fresh; }
    T* take() {
        if (!(middle.load(std::memory_order_acquire) & fresh)) return nullptr;
        reader = middle.exchange(reader, std::memory_order_acq_rel) & ~fresh;
        return slots + reader;
    }
};

template<unsigned ticks_per_ms> struct Timing {
    unsigned bins[8001]{}, count = 0, missed = 0;
    double maximum = 0;
    void record(double duration, double period) {
        ++bins[std::min(8000, int(duration*1000*ticks_per_ms + .5))];
        ++count;
        maximum = std::max(maximum, duration);
        missed += duration > period;
    }
    double percentile(unsigned p) const {
        if (!count) return 0;
        unsigned n = 0;
        for (int j = 0; j < 8000; ++j) {
            n += bins[j];
            if (100*n >= p*count) return double(j)/ticks_per_ms;
        }
        return maximum*1000;
    }
};

class Predictive;

template<class Planner> class Worker {
    struct Result { double start; typename Planner::Solution plan; };
    Latest<Request> requests;
    Latest<Result> results;
    const Options options;
    Planner planner;
    int event = eventfd(0, EFD_CLOEXEC);
    int finished = -1;
    double available_at = 0;
    std::atomic<double> measured{0};
    std::atomic<bool> done{false};
    std::atomic<int> ready{0};
    std::thread thread;
    std::atomic<bool> stale_reference{false};

    bool wake() {
        const uint64_t one = 1;
        return ::write(event, &one, sizeof one) == sizeof one;
    }
    void work() noexcept {
        try {
            run();
        } catch (...) {
            ready = -1;
            if (finished >= 0) {
                const uint64_t one = 1;
                ::write(finished, &one, sizeof one);
            }
        }
    }
    void run() {
        omp_set_dynamic(0);
        int failed = 0;
        #pragma omp parallel num_threads(options.workers) reduction(|:failed)
        {
            failed |= !options.plan.apply();
        }
        if (failed) { ready = -1; return; }
        planner.reset();
        ready = 1;
        while (!done.load(std::memory_order_acquire)) {
            uint64_t n;
            if (::read(event, &n, sizeof n) != sizeof n) {
                if (errno == EINTR) continue;
                return;
            }
            if (done.load(std::memory_order_acquire)) return;
            if (auto* request = requests.take()) {
                const double begin = now();
                if (options.virtual_time) request->deadline = begin + .020*options.stride - .003;
                auto& result = results.write();
                result.start = request->start;
                const bool completed = planner.plan(*request, result.plan);
                const double end = now();
                const double period = request->deadline+.003-begin;
                double cost = end-begin;
                wall.record(cost, period);
                if constexpr (std::is_same_v<Planner, Predictive>) {
                    if (planner.stale) stale_reference = true;
                    if (options.virtual_time) cost = planner.cost();
                }
                timing.record(cost, period);
                if (completed) results.publish();
                if (options.virtual_time) {
                    measured.store(cost);
                    const uint64_t one = 1;
                    if (::write(finished, &one, sizeof one) != sizeof one) return;
                }
            }
        }
    }
public:
    Timing<100> timing, wall;
    template<class... Args>
    explicit Worker(const Options& cfg, Args... args) : options(cfg), planner(cfg.workers, args...) {}
    const Planner& summary() const { return planner; }  // after stop()
    ~Worker() {
        if (thread.joinable()) stop();
        if (event >= 0) close(event);
        if (finished >= 0) close(finished);
    }
    bool start() {
        if (event < 0) return false;
        if (options.virtual_time && (finished = eventfd(0, EFD_CLOEXEC)) < 0) return false;
        thread = std::thread(&Worker::work, this);
        while (!ready.load()) usleep(100);
        return ready > 0;
    }
    bool failed() const { return ready < 0; }
    bool stale() const { return stale_reference; }
    void stop() {
        done = true;
        wake();
        thread.join();
        if constexpr (std::is_same_v<Planner, Predictive>) {
            try { planner.synchronize(); } catch (...) { ready = -1; }
        }
    }
    bool submit(const State& state, const Reference& reference, double start,
                const Command& previous, const Command& held) {
        auto& request = requests.write();
        request.state = state;
        reference.snapshot(request.window);
        request.start = start;
        // Absolute slot deadline: a late wake-up reduces the available search time.
        request.stride = options.stride;
        request.deadline = reference.epoch + start + .020*options.stride - .003;
        request.previous = previous;
        request.held = held;
        requests.publish();
        return wake();
    }
    // In simulated time, pause the simulator for CPU work, then charge that
    // measured interval before exposing the result. Never block a wall tick.
    bool await_plan(double t) {
        pollfd input{finished, POLLIN, 0};
        uint64_t n;
        if (poll(&input, 1, 2000) != 1 || ::read(finished, &n, sizeof n) != sizeof n) return false;
        // Freeze only the simulator while a concurrent reference is measured.
        // Its own virtual release time, not this barrier, decides visibility.
        if constexpr (std::is_same_v<Planner, Predictive>) {
            try { planner.synchronize(); } catch (...) { ready = -1; }
        }
        available_at = t + measured.load();
        return true;
    }
    bool busy(double t) const { return t+1e-9 < available_at; }
    const Result* take(double t) { return busy(t) ? nullptr : results.take(); }
};
} // namespace rt
