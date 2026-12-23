/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#ifndef CCUBES_LUT_WORKER_HPP
#define CCUBES_LUT_WORKER_HPP
#include <cstddef>

namespace lut {
// Scoped to an instrumented callback. No global counters in hot loops.
struct WorkerCounts {
    std::size_t jobs=0, claims=0, reductions=0;
    double wait=0;
};
inline thread_local WorkerCounts *worker_counts=nullptr;
}
#endif
