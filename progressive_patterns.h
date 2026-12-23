/*
    Copyright (c) 2016–2026, Adrian Dusa
    All rights reserved.

    License: Academic Non-Commercial License (see LICENSE file for details).
    SPDX-License-Identifier: LicenseRef-ANCL-AdrianDusa
*/

#ifndef PROGRESSIVE_PATTERNS_H
#define PROGRESSIVE_PATTERNS_H

#include "progressive_cover.h"

ProgressiveCoverStatus progressive_pattern_cover(const PIstorage *rows,
                                                 const ProgressiveCoverOptions *options,
                                                 ProgressiveCoverResult *result);

/* Run while the normalized rows and retained native columns are available. */
bool progressive_large_chart_eligible(const WeightedMMCSPreparedRows *p, int columns, int k);
void progressive_large_chart(const WeightedMMCSPreparedRows *p, int columns, const int *patterns,
                             const uint64_t *coverage, int limit, size_t memory,
                             ProgressiveCoverResult *result);

bool progressive_finish_outputs(PIstorage *outputs, int width, int count, bool binary_points,
                                const ProgressiveCoverOptions *options, ProgressiveCoverResult *results);

/* Run after scalar selection and any requested proofs on binary point rows. */
void ordinary_binary_finish(PIstorage *outputs, int width, int count, int threads,
                            bool preserve_counts);

#endif
