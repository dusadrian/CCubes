/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#ifndef CCUBES_LUT_AIG_HPP
#define CCUBES_LUT_AIG_HPP

#include "lut_packing.hpp"
#include <functional>

namespace lut {
// Independent structural estimate. Constants, wires and phases are free.
// The mapped cut count is a ranking score, not a technology-mapping result.
struct AigEstimate {
    int area;
    int depth;
    int ands;
};
// Synchronous per-level dispatch. Callers already scoring in parallel
// leave this empty to avoid nested teams.
using AigDispatch = std::function<void(std::size_t,const std::function<void(std::size_t)> &)>;
AigEstimate estimate_aig(const Cover &cover, int width, int outputs, int k = 6,
                         const AigDispatch &dispatch = {});
}
#endif
