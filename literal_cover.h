/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#ifndef CCUBES_LITERAL_COVER_H
#define CCUBES_LITERAL_COVER_H

#include "pichart_view.h"

#define LITERAL_COVER_MAX_TERMS 128

typedef struct {
    uint64_t literals, work, nodes;
    bool complete;
} LiteralCoverResult;

/* Search all chart columns at exactly k distinct indices. Costs are nonnegative
 * input literal counts. Only write selected[0..k) on a strict improvement over
 * incumbent. An incomplete search can still return a feasible improvement.
 * Completion concerns this chart and k alone. Both limits must be positive. */
LiteralCoverResult literal_cover_search(const PIChartView *chart, const int *cost,
                                        int k, uint64_t incumbent, int *selected,
                                        uint64_t work, size_t memory);

/* Minimize product count first, then literals. On strict improvement set
 * *k to the winning size and write selected[0..*k). The original *k is
 * both the incumbent product count and the capacity of selected. */
LiteralCoverResult literal_cover_minimize(const PIChartView *chart, const int *cost,
                                          int *k, uint64_t incumbent, int *selected,
                                          uint64_t work, size_t memory);

#endif
