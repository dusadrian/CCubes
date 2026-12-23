/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#ifndef CCUBES_LUT_WINDOW_HPP
#define CCUBES_LUT_WINDOW_HPP
#include <algorithm>
#include <cstddef>

namespace lut {
// Only affects speculative lookahead. Neither the offer budget nor the
// ordered prefix committed by the coordinator depends on elapsed time.
class RecipientWindow {
    double success=0.05, micros=24;
public:
    std::size_t size(std::size_t workers,int remaining,bool missed) const {
        // Aim for about 120 us per batch at the observed throughput.
        // Cap exposure near a stop by the expected probes for half the
        // remaining offers. Grow after a miss, even on a 64-worker node.
        const double per_lane=std::clamp(120.0/micros,2.0,6.0);
        const double limit=remaining*0.5/std::max(0.005,success);
        const double desired=std::min(per_lane*workers,limit)*(missed ? 1.5 : 1.0);
        return std::clamp<std::size_t>(std::size_t(desired+0.5),4,8*workers);
    }
    std::size_t lanes(std::size_t workers,std::size_t count) const {
        // Keep two or more cheap probes per worker when possible.
        return std::min(workers,micros<16 ? (count+1)/2 : count);
    }
    void observe(std::size_t evaluated,std::size_t consumed,int offers,
                 std::size_t team,double elapsed_us) {
        // Bound the influence of a preempted worker. Only committed
        // candidates contribute to the estimated offer probability.
        const double cost=std::clamp(elapsed_us*team/evaluated,1.0,120.0);
        micros+=(cost-micros)/16;
        success+=(double(offers)/consumed-success)/16;
    }
};
}
#endif
