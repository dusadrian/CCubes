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

void progressive_pattern_joint_finish(PIstorage *outputs, int width, int count,
                                      const ProgressiveCoverOptions *options);

#endif
