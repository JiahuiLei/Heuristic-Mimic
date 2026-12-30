#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace codemimic::online {
// Gaussian mean over neighbors in time; the ends repeat. sigma in samples.
template<class T> void smooth_samples(std::vector<T>& a, double sigma) {
    const int n = a.size(), r = int(4*sigma + 0.5);
    static thread_local std::vector<double> w;
    w.resize(r + 1);
    double total = 0;
    for (int i = 0; i <= r; ++i) total += (i ? 2 : 1)*(w[i] = std::exp(-0.5*i*i/(sigma*sigma)));
    static thread_local std::vector<T> in;
    in = a;
    for (int i = 0; i < n; ++i) {
        T s = in[i]*w[0];
        for (int k = 1; k <= r; ++k) s += w[k]*(in[std::max(0, i-k)] + in[std::min(n-1, i+k)]);
        a[i] = s/total;
    }
}
}  // namespace codemimic::online
