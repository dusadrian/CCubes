/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */

#ifndef CCUBES_PATTERN_COVERAGE_H
#define CCUBES_PATTERN_COVERAGE_H

#include "native_sat_support.h"

typedef enum { PATTERNS_VALID, MISSED_ON, HIT_OFF, CHECK_STOPPED } PatternCheck;

/* Search for an uncovered part of one ON pattern. Split only on a free
 * literal of a compatible term. A term containing the current region
 * discharges that entire branch. Negative selected entries omit terms without
 * changing the stride of the cover. The caller supplies two input-width buffers. */
static inline PatternCheck uncovered_point(const int *pattern, int inputs, const int *cover,
                                           int terms, const int *selected, int *point,
                                           int *stack, NsatBudget *b)
{
    size_t bytes = (size_t)inputs * sizeof(int);
    if (b) {
        if (!nsat_copy(b, point, pattern, bytes)) return CHECK_STOPPED;
    } else {
        memcpy(point, pattern, bytes);
    }
    int depth = 0;
    for (;;) {
        int split = -1;
        bool covered = false;
        for (int t = 0; t < terms; ++t) {
            if (selected && selected[t] < 0) continue;
            int free_input = -1;
            int i = 0;
            for (; i < inputs; ++i) {
                if (b && !nsat_work(b, 1)) return CHECK_STOPPED;
                int value = cover[(size_t)i * terms + t];
                if (!value) continue;
                if (point[i] && point[i] != value) break;
                if (!point[i]) free_input = i;
            }
            if (i < inputs) continue;
            if (free_input < 0) { covered = true; break; }
            split = free_input;
        }
        if (!covered) {
            if (split < 0) {
                for (int i = 0; i < inputs; ++i) if (!point[i]) point[i] = 1;
                return MISSED_ON;
            }
            stack[depth++] = split;
            point[split] = 1;
            continue;
        }
        while (depth && point[stack[depth - 1]] == 2) point[stack[--depth]] = 0;
        if (!depth) return PATTERNS_VALID;
        point[stack[depth - 1]] = 2;
    }
}

#endif
