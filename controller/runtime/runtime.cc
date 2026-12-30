#include <charconv>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>

#include "predictive.h"
#include "shooting.h"
#include "worker.h"

namespace rt {
namespace {
volatile sig_atomic_t interrupted = 0;
void interrupt(int) { interrupted = 1; }

void sleep_until(double deadline) {
    timespec ts{time_t(deadline), 0};
    ts.tv_nsec = long((deadline-ts.tv_sec)*1e9);
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR && !interrupted) {}
}

void report_work(const Options& options, const Predictive& solver) {
    std::printf(",\"iterations\":%d", options.iterations);
    if (options.virtual_time) {
        std::printf(",\"plan_cpu_ms_p50\":%.3f,\"plan_cpu_ms_p99\":%.3f,\"plan_cpu_ms_max\":%.3f,"
                    "\"reference_ms_p50\":%.3f,\"reference_ms_p99\":%.3f,\"reference_ms_max\":%.3f",
                    solver.plan_cpu.percentile(50), solver.plan_cpu.percentile(99), solver.plan_cpu.maximum*1000,
                    solver.ref_charge.percentile(50), solver.ref_charge.percentile(99), solver.ref_charge.maximum*1000);
    }
    std::printf(",\"short_paths\":%u,\"reference_age_ms_max\":%.3f,\"reference_cpu_ms_p99\":%.3f,"
                "\"reference_wall_ms_p99\":%.3f,\"reference_wall_ms_max\":%.3f,\"handover_ms\":%.3f",
                solver.shortened(), solver.oldest*1000, solver.ref_cpu.percentile(99),
                solver.ref_wall.percentile(99), solver.ref_wall.maximum*1000, Predictive::HANDOVER*1000);
}

void report_work(const Options& options, const Shooting& solver) {
    const int per_round = options.budget/options.rounds;
    std::printf(",\"budget\":%d,\"rounds\":%d,\"plans_by_work\":[", options.budget, options.rounds);
    const char* separator = "";
    for (int n = 0; n <= options.budget; n += 8) {
        const unsigned count = solver.plans(n);
        if (!count) continue;
        std::printf("%s{\"rollouts\":%d,\"complete_rounds\":%d,\"plans\":%u}", separator, n, n/per_round, count);
        separator = ",";
    }
    std::putchar(']');
}

struct Run {
    Reference reference;
    Estimator estimator;
    Timing<1000> tick;
    double first_ms = 0, last_plan = 0;
    double stop_wait = 0;
    int skipped = 0, submitted = 0, applied = 0;
    explicit Run(int fd) : reference(fd) {}

    template<class Planner>
    const char* control(IO& io, Worker<Planner>& worker, const Options& options) {
        typename Planner::Feedback feedback;
        if (!options.tick.apply()) return "tick_scheduling";
        if (options.simulation >= 0) {
            pollfd fd{options.simulation, POLLIN, 0};
            if (send(fd.fd, "R", 1, MSG_DONTWAIT | MSG_NOSIGNAL) != 1 || poll(&fd, 1, 500) != 1)
                return "simulation_start";
        }
        if (!reference.start(options.virtual_time)) return "reference_start";
        const double first_window = now();
        // Wake 1 ms after each sender boundary, leaving room for transport jitter.
        const double origin = reference.epoch + .001;
        int64_t last_slot = -1;
        int64_t quiet_since = -1;
        Command previous{};
        for (int64_t i = 0; !interrupted; ++i) {
            if (!options.virtual_time) sleep_until(origin + i*.004);
            if (interrupted) break;
            const double begin = now();
            io.waiting = 0;
            const int64_t due = options.virtual_time ? i : int64_t((begin-origin)*250);
            if (due > i && i > 0) {
                skipped += int(due-i);
                if (due-i >= 5) return "stale_tick";
                i = due;
            }
            const int64_t slot = i/5;
            const double t = i*.004;
            if (!options.virtual_time) {
                if (const auto* reason = reference.advance(slot)) return reason;
            }
            const auto* fault = estimator.drain(io, reference.current(), reference.epoch,
                                                options.virtual_time ? 2*i : -1);
            if (fault) return fault;
            if (options.virtual_time) {
                // The sender emits the next reference before the last sensor in the pair.
                if (const auto* reason = reference.advance(slot)) return reason;
            }
            if (worker.failed()) return "planner_exception";
            if (worker.stale()) return "stale_corrected_reference";
            if (excess_tilt(estimator.last.quat, reference.current()+3)) return "relative_tilt";
            if (reference.end_slot >= 0) {
                const int64_t waited = i - 5*reference.end_slot;
                stop_wait = waited*.004;
                const auto* v = estimator.state.v;
                const bool slow = v[0]*v[0]+v[1]*v[1]+v[2]*v[2] < .1*.1 &&
                                  v[3]*v[3]+v[4]*v[4]+v[5]*v[5] < .5*.5;
                if (!slow || waited < 5*reference.landing_slots) quiet_since = -1;
                else if (quiet_since < 0) quiet_since = i;
                if ((quiet_since >= 0 && i-quiet_since >= 75) || waited >= 500) return "end";
            }
            if (last_slot < 0) feedback.reset(estimator.state);
            if (auto* result = worker.take(t)) {
                if (expired(t, result->start, options.stride)) return "stale_plan";
                feedback.use(result->plan, result->start + options.stride*.020);
                last_plan = t;
                ++applied;
            }
            if (expired(t, last_plan, options.stride)) return "stale_plan";
            Command cmd = feedback.tick(estimator.state, t);
            if (!limit(cmd, estimator.last)) return "invalid_command";
            if (!io.write(Output{i, options.virtual_time ? t : now(), cmd})) return "command_io";
            if (last_slot < 0) first_ms = (now()-(options.virtual_time ? first_window : reference.epoch))*1000;
            bool requested = false;
            if (slot != last_slot) {
                for (int j = 0; j < 2; ++j)
                    estimator.state.x[j] += .005*(reference.current()[j]-estimator.state.x[j]);
                if (slot % options.stride == 0 && !worker.busy(t)) {
                    if (!worker.submit(feedback.planning_state(estimator.state), reference, slot*.020,
                                       last_slot < 0 ? cmd : previous, cmd))
                        return "planner_io";
                    ++submitted;
                    requested = true;
                }
                last_slot = slot;
            }
            previous = cmd;
            tick.record(now()-begin-io.waiting, .004);
            if (options.virtual_time && requested && !worker.await_plan(t)) return "planner_timeout";
        }
        return "interrupted";
    }

    template<class Planner, class... Args> int execute(IO& io, const Options& options, Args... args) {
        auto worker = std::make_unique<Worker<Planner>>(options, args...);
        if (!worker->start()) { std::fprintf(stderr, "Planner startup or scheduling failed\n"); return 2; }
        // WindowReference still allocates while correcting the clip on the MPC worker.
        Eigen::internal::set_is_malloc_allowed(std::is_same_v<Planner, Predictive>);
        const char* reason = control(io, *worker, options);
        Command damping{};
        std::fill_n(damping.kd, 24, 3.f);
        if (!io.write(Output{-1, options.virtual_time ? estimator.sent : now(), damping})) reason = "damping_io";
        worker->stop();
        Eigen::internal::set_is_malloc_allowed(true);
        const auto& plan = worker->timing;
        std::printf("{\"plan_ms_p99\":%.3f,\"plan_misses\":%u,\"tick_ms_p99\":%.3f,\"tick_misses\":%u,"
                    "\"planner\":\"%s\",\"reason\":\"%s\",\"first_ms\":%.3f,\"plan_ms_p50\":%.3f,\"plan_ms_max\":%.3f,"
                    "\"ticks\":%u,\"skipped_ticks\":%d,\"packets\":%d,\"lost_packets\":%d,\"held_frames\":%d,"
                    "\"late_frames\":%d,\"submitted\":%d,\"finished\":%u,\"applied\":%d,",
                    plan.percentile(99), plan.missed, tick.percentile(99), tick.missed+skipped, options.planner, reason,
                    first_ms, plan.percentile(50), plan.maximum*1000, tick.count, skipped, estimator.packets, estimator.lost,
                    reference.held, reference.late, submitted, plan.count, applied);
        std::printf("\"stop_wait_s\":%.3f,", stop_wait);
        std::printf("\"virtual_time\":%s,", options.virtual_time ? "true" : "false");
        std::printf("\"plan_wall_ms_p50\":%.3f,\"plan_wall_ms_p99\":%.3f,\"plan_wall_ms_max\":%.3f,"
                    "\"plan_wall_misses\":%u,\"plan_clock\":\"%s\",", worker->wall.percentile(50),
                    worker->wall.percentile(99), worker->wall.maximum*1000, worker->wall.missed,
                    options.charge_fd >= 0 ? "backpack" :
                    options.virtual_time && std::is_same_v<Planner, Predictive> ? "cpu_chain" : "wall");
        std::printf("\"source_sha\":\"%s\",\"plan_hz\":%.6f,\"workers\":%d",
                    CODEMIMIC_SOURCE_SHA, 50./options.stride, options.workers);
        report_work(options, worker->summary());
        std::puts("}");
        return std::strcmp(reason, "end") == 0 ? 0 : 1;
    }
};

[[noreturn]] void usage() {
    std::fprintf(stderr, "runtime --reference-fd FD (--sim-fd FD [--virtual-time] | --dry-log FILE) [--planner search|mpc] "
                 "[--workers 1..5] [--plan-hz 50|25|16.6667|12.5|10] [--rounds N] [--budget N (8..512 per round, multiples of 8)] "
                 "[--iterations 1|2|3 (mpc)] [--charge-fd FD (virtual mpc)] "
                 "[--tick-cpu N] [--plan-cpus N,N,...] [--reference-cpu N] "
                 "[--tick-priority 0..99] [--plan-priority 0..99]\n");
    std::exit(2);
}
int integer(const char* text, int max) {
    const char* end = text + std::strlen(text);
    int value;
    auto r = std::from_chars(text, end, value);
    if (r.ec != std::errc{} || r.ptr != end || value < 0 || value > max) usage();
    return value;
}
Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc;) {
        if (!std::strcmp(argv[i], "--virtual-time")) { o.virtual_time = true; ++i; continue; }
        if (i+1 >= argc) usage();
        auto is = [&](const char* key) { return std::strcmp(argv[i], key) == 0; };
        auto* value = argv[i+1];
        if (is("--sim-fd")) o.simulation = integer(value, 1<<20);
        else if (is("--reference-fd")) o.reference = integer(value, 1<<20);
        else if (is("--dry-log")) o.log = value;
        else if (is("--planner")) o.planner = value;
        else if (is("--workers")) o.workers = integer(value, 5);
        else if (is("--budget")) o.budget = integer(value, 2048);
        else if (is("--rounds")) o.rounds = integer(value, 256);
        else if (is("--iterations")) {
            o.iterations = integer(value, 3);
            if (!o.iterations) usage();
        }
        else if (is("--charge-fd")) o.charge_fd = integer(value, 1<<20);
        else if (is("--plan-hz")) {
            char* end;
            const double hz = std::strtod(value, &end);
            if (*end || !(hz >= 10 && hz <= 50)) usage();
            o.stride = int(std::round(50/hz));
            if (std::abs(hz-50./o.stride) > .001) usage();
        }
        else if (is("--tick-priority")) o.tick.priority = integer(value, 99);
        else if (is("--plan-priority")) o.plan.priority = integer(value, 99);
        else if (is("--tick-cpu")) CPU_SET(integer(value, CPU_SETSIZE-1), &o.tick.cpus);
        else if (is("--reference-cpu")) CPU_SET(integer(value, CPU_SETSIZE-1), &o.correction.cpus);
        else if (is("--plan-cpus")) {
            do {
                auto* comma = std::strchr(value, ',');
                if (comma) *comma = 0;
                CPU_SET(integer(value, CPU_SETSIZE-1), &o.plan.cpus);
                value = comma ? comma+1 : nullptr;
            } while (value);
        } else usage();
        i += 2;
    }
    if (o.reference < 0 || (o.simulation < 0) != bool(o.log) || o.simulation == o.reference ||
        (o.virtual_time && o.simulation < 0) ||
        !o.workers || (std::strcmp(o.planner, "search") && std::strcmp(o.planner, "mpc"))) usage();
    if (!std::strcmp(o.planner, "search") &&
        (o.iterations || o.charge_fd >= 0 || !o.budget || !o.rounds || o.budget%(8*o.rounds) || o.budget/o.rounds > 512)) usage();
    if (o.charge_fd >= 0 && (!o.virtual_time || o.charge_fd == o.reference || o.charge_fd == o.simulation ||
                             o.workers != 2 || o.stride != 2)) usage();
    if (!o.iterations) o.iterations = online::Planner::ITERATIONS;
    return o;
}
} // namespace
} // namespace rt

int main(int argc, char** argv) {
    using namespace rt;
    const auto options = parse(argc, argv);
    std::signal(SIGINT, interrupt);
    std::signal(SIGTERM, interrupt);
    std::unique_ptr<IO> io;
    if (options.log) {
        int fd = open(options.log, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd < 0) { std::perror(options.log); return 2; }
        io = std::make_unique<Dry>(fd);
    } else io = std::make_unique<Simulation>(options.simulation, options.virtual_time);
    Run run(options.reference);
    if (!std::strcmp(options.planner, "mpc")) return run.execute<Predictive>(*io, options, options);
    return run.execute<Shooting>(*io, options, options.budget, options.rounds);
}
