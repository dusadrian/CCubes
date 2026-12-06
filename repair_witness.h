/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#ifndef REPAIR_WITNESS_H
#define REPAIR_WITNESS_H

#include <stdbool.h>
#include <stdint.h>

/* Callers validate both witnesses on the same chart. Fixed exterior cubes
 * contribute the same literal cost to every feasible residual witness. */
static inline bool repair_witness_preferred(const int *cost, const int *candidate, int count,
                                            const int *current, int size) {
    if (count <= 0) {
        return false;
    }
    if (size <= 0 || count != size) {
        return size <= 0 || count < size;
    }
    if (!cost) {
        return false;
    }
    int64_t difference = 0;
    for (int i = 0; i < count; ++i) {
        difference += (int64_t)cost[candidate[i]] - cost[current[i]];
    }
    return difference < 0;
}
#endif
