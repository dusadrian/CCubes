/*
    Copyright (c) 2016–2026, Adrian Dusa
    All rights reserved.

    License: Academic Non-Commercial License (see LICENSE file for details).
    SPDX-License-Identifier: LicenseRef-ANCL-AdrianDusa
*/

#ifndef CCUBES_CLI_H
#define CCUBES_CLI_H

#include <stdbool.h>
#include <stdio.h>

#include "systematic_certify.h"

typedef enum {
    IPC_REPAIR_DEFAULT = 0,
    IPC_REPAIR_ENABLED,
    IPC_REPAIR_DISABLED
} IpcRepairMode;

/* Paths borrow argv storage. Parsing never modifies argv or opens files. */
typedef struct {
    int bits_per_word;
    int threads;
    bool adaptive_projection;
    int weights;
    int solver;
    int effort;
    bool deterministic;
    bool single_output;
    bool lut;
    int lut_size;
    char *lut_resume, *lut_replay;
    bool certify;
    bool certify_systematic;
    double systematic_sat_overlap;
    SystematicBudget systematic_budget;
    bool systematic_stage_limits_explicit;
    bool systematic_work_explicit;
    NsatCoverStrengthening systematic_strengthening;
    bool systematic_strengthening_explicit;
    bool systematic_reuse, systematic_descent_explicit;
    bool pool;
    bool lock_stats;
    double checkpoint_after;
    double checkpoint_every;
    char *checkpoint;
    char *resume;
    char *inspect;
    int inspect_level;
    bool debug;
    bool debug_level_explicit;
    int debug_level;
    char *debug_file;
    char *log_file;
    char *source;
    char *destination;
    bool legacy_options;
    bool progressive_cover;
    bool ipc_fast;
    IpcRepairMode ipc_repair;
    const char *route;
} CliOptions;

/* Returns 0 on success, 1 for help, -1 for an error (written to err). */
int cli_parse(int argc, char *const argv[], CliOptions *options, FILE *err);
void cli_help(FILE *out);

#endif
