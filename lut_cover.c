/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#include "lut_cover.h"
#ifdef CCUBES_DISCOVERY_MPI
#include "ipc_discovery_mpi.h"
#endif
#include "ccubes_threads.h"
#include "progressive_cover.h"
#include "progressive_literal_polish.h"
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

int lut_cover_team_size(void) {
    return ccubes_effective_thread_count(ccubes_thread_count());
}

/* Revisit private ON rows after pair moves. Both kernels restore the
 * validated incumbent on scratch exhaustion or a rejected proposal. */
static void polish(PIstorage *points, int width, ProgressiveCoverResult *result,
                   const ProgressiveCoverOptions *options) {
    WeightedMMCSPreparedRows prepared;
    if (!bounded_mmcs_prepare_binary_rows(points, width, &prepared)) return;
    ProgressiveLiteralPolishStats stats;
    int terms = result->cardinality;
    prepared.polarity = options->seed_polarity;
    uint64_t budget = options->memory_budget_bytes;
    for (int pass = 0; pass < 4; ++pass) {
        progressive_literal_polish(&prepared, terms, result->solution,
            options->requested_threads, PROGRESSIVE_LITERAL_POLISH_NODES, budget, &stats);
        if (pass == 3 || terms < 2 ||
            !progressive_literal_pair_polish(&prepared, terms, result->solution,
                PROGRESSIVE_PAIR_WORK, budget, &stats) || !stats.pairs_replaced) break;
    }
    bounded_mmcs_prepared_rows_destroy(&prepared);
}

int lut_cover_solve(LutCover *problem, int width, LutTimes *times) {
    PIstorage points = {0};
    points.inputs = width;
    points.outputs = 1;
    points.ON_set = problem->on;
    points.OFF_set = problem->off;
    points.ON_minterms = problem->positives;
    points.OFF_minterms = problem->negatives;
    ProgressiveCoverResult result = {0};
    ProgressiveCoverOptions options;
    progressive_cover_options_default(&options, width, width, 2);
    options.joint_progress = true;
    options.lut_seed = true;
    options.seed_polarity = problem->polarity;
    options.joint_candidate_bytes = (size_t)64 * 1024 * 1024;
    options.native_exact_pricing = false;
    /* Keep speculative, time-dependent repair out of the LUT seed. */
    options.native_repair_pricing = false;
    /* Avoid exhaustive prefix enumeration for a seed whose objective
     * will be replaced by the packed circuit cost. */
    options.greedy_forced_prefix_depth = 0;
    options.greedy_multi_start = false;
    options.stop_on_stalled_recovery = true;
    /* One team prices one output. The multi-output scheduler would
     * clamp its inner team to one for a single problem. */
#ifdef CCUBES_DISCOVERY_MPI
    ccubes_mpi_lut_begin(ccubes_thread_count());
#endif
    uint64_t started = ccubes_monotonic_nanoseconds();
    clock_t cpu = clock();
    ProgressiveCoverStatus status = progressive_cover_run_with_options(&points, width, &options, &result);
    times->ipc_wall = (ccubes_monotonic_nanoseconds()-started)/1e9;
    times->ipc_cpu = (double)(clock()-cpu)/CLOCKS_PER_SEC;
#ifdef CCUBES_DISCOVERY_MPI
    ccubes_mpi_lut_end();
#endif
    fprintf(stderr, "LUT_IPC requested=%d pricing_workers=%d recovery_workers=%d "
            "rounds=%d columns=%d seconds=%.9f cpu=%.9f\n", options.requested_threads,
            result.pricing_threads, result.native_feasibility_jump_threads_used,
            result.pricing_rounds, result.joint_candidate_count,
            times->ipc_wall, times->ipc_cpu);
    int ok = (status == PROGRESSIVE_COVER_OK || status == PROGRESSIVE_COVER_RESOURCE_LIMIT)
             && result.incumbent_valid && result.solution && result.cardinality > 0;
    if (ok) {
        started = ccubes_monotonic_nanoseconds();
        cpu = clock();
        polish(&points, width, &result, &options);
        times->polish_wall = (ccubes_monotonic_nanoseconds()-started)/1e9;
        times->polish_cpu = (double)(clock()-cpu)/CLOCKS_PER_SEC;
        problem->terms = result.cardinality;
        problem->solution = result.solution;
        result.solution = NULL;
        problem->columns = result.joint_candidates;
        problem->column_count = result.joint_candidate_count;
        result.joint_candidates = NULL;
    }
    progressive_cover_result_destroy(&result);
    return ok;
}
