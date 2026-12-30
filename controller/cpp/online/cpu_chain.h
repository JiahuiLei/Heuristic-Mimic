#pragma once

#include <algorithm>
#include <ctime>
#include <omp.h>

namespace codemimic::online {
inline double thread_cpu() {
    timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return ts.tv_sec + ts.tv_nsec*1e-9;
}

// Serial work runs on the caller. Replace each parallel region's caller CPU
// (which can include spinning at a barrier) with the longest worker's work.
class CpuChain {
    double adjustment = 0;
public:
    bool enabled = false;
    void reset() { adjustment = 0; }
    double elapsed(double caller_cpu) const { return caller_cpu + adjustment; }

    enum class Order { blocks, round_robin, dynamic };
    template<Order order, class F>
    void parallel(int threads, int count, F body) {
        const bool measure = enabled;
        const double fork = measure ? thread_cpu() : 0;
        double longest = 0;
        #pragma omp parallel num_threads(threads) reduction(max:longest)
        {
            const double begin = measure ? thread_cpu() : 0;
            if constexpr (order == Order::dynamic) {
                #pragma omp for schedule(dynamic,1) nowait
                for (int i = 0; i < count; ++i) body(i);
            } else if constexpr (order == Order::round_robin) {
                #pragma omp for schedule(static,1) nowait
                for (int i = 0; i < count; ++i) body(i);
            } else {
                #pragma omp for schedule(static) nowait
                for (int i = 0; i < count; ++i) body(i);
            }
            longest = measure ? thread_cpu()-begin : 0;
        }
        if (measure) adjustment += longest - (thread_cpu()-fork);
    }
};
}  // namespace codemimic::online
