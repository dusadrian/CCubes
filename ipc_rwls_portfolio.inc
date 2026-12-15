/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE.
   Terminal recovery owns the final chart. Groups exchange only the winning
   cube patterns: a newly priced column has no meaning in another group's index. */
#include "ipc_rwls_portfolio.h"
#ifdef CCUBES_DISCOVERY_MPI
#include "ipc_rwls_mpi.h"
#include "ipc_discovery_mpi.h"
#endif

static int portfolio_ranks(void) {
#ifdef CCUBES_DISCOVERY_MPI
    return ccubes_mpi_rwls_ranks();
#else
    return 1;
#endif
}
static uint64_t portfolio_sum(uint64_t n, int ranks) {
#ifdef CCUBES_DISCOVERY_MPI
    if (ranks > 1)
        MPI_Allreduce(MPI_IN_PLACE, &n, 1, MPI_UINT64_T, MPI_SUM, ccubes_mpi_team());
#endif
    return n;
}
static void portfolio_broadcast(void *data, size_t bytes, int ranks) {
#ifdef CCUBES_DISCOVERY_MPI
    unsigned char *p = data;
    while (ranks > 1 && bytes) {
        int chunk = bytes > INT_MAX ? INT_MAX : (int)bytes;
        MPI_Bcast(p, chunk, MPI_BYTE, 0, ccubes_mpi_team());
        p += chunk;
        bytes -= (size_t)chunk;
    }
#endif
}
static int64_t portfolio_min(int64_t n, int ranks) {
#ifdef CCUBES_DISCOVERY_MPI
    if (ranks > 1)
        MPI_Allreduce(MPI_IN_PLACE, &n, 1, MPI_INT64_T, MPI_MIN, ccubes_mpi_team());
#endif
    return n;
}

typedef struct {
    int *patterns;
    int size, groups, workers, families;
    uint64_t iterations;
} PortfolioWinner;

/* Rank zero uses its live immutable arrays. Followers allocate once per rank
   and share them between all local groups. No worker thread enters MPI. */
static PortfolioWinner run_portfolio_ranks(RwlsPortfolioJob job, const uint64_t *on,
                                           const uint64_t *off, const uint64_t *coverage,
                                           const int *patterns, const int *start, int ranks,
                                           uint64_t deadline, int requests, double patience) {
    PortfolioWinner winner = {0};
    uint64_t begun = ccubes_monotonic_nanoseconds();
    int rank = 0, first = 0;
#ifdef CCUBES_DISCOVERY_MPI
    if (ranks > 1)
        MPI_Comm_rank(ccubes_mpi_team(), &rank);
#endif
    portfolio_broadcast(&job, sizeof(job), ranks);
    portfolio_broadcast(&requests, sizeof(requests), ranks);
    portfolio_broadcast(&patience, sizeof(patience), ranks);
    int threads = ccubes_effective_thread_count(requests);
#ifdef CCUBES_DISCOVERY_MPI
    if (ranks > 1 && threads > ccubes_mpi_portfolio_threads())
        threads = ccubes_mpi_portfolio_threads();
#endif
    int local = threads / RWLS_GROUP_WORKERS;
    uint64_t groups = portfolio_sum(local, ranks);
    if (groups < RWLS_PORTFOLIO_MIN_GROUPS || groups > INT_MAX / 5)
        return winner;
    job.groups = (int)groups;
    job.repair = job.repair && ccubes_rwls_repair_enabled(job.hosts, job.groups);
#ifdef CCUBES_DISCOVERY_MPI
    if (job.repair) {
        int host = ccubes_mpi_portfolio_host_leader();
        int64_t first_host = portfolio_min(local ? host : INT_MAX, ranks);
        int64_t last_host = -portfolio_min(local ? -host : INT_MAX, ranks);
        job.repair = first_host < last_host;
    }
#endif
#ifdef CCUBES_DISCOVERY_MPI
    if (ranks > 1) {
        MPI_Exscan(&local, &first, 1, MPI_INT, MPI_SUM, ccubes_mpi_team());
        if (!rank)
            first = 0;
    }
#endif
    size_t stride = (size_t)(job.inputs - 1) / 64 + 1;
    size_t lengths[] = {
        sizeof(uint64_t) * stride * job.rows, sizeof(uint64_t) * stride * job.off_rows,
        sizeof(uint64_t) * (size_t)job.words * job.columns,
        sizeof(int) * (size_t)job.inputs * job.columns, sizeof(int) * (size_t)job.start_size};
    const void *source[] = {on, off, coverage, patterns, start};
    void *buffers[5] = {0};
    RwlsGroupResult *result = calloc(local ? local : 1, sizeof(*result));
    int ready = result != NULL;
    uint64_t replica_bytes = 0;
    for (int i = 0; i < 5; i++)
        replica_bytes += lengths[i];
    if (rank && replica_bytes >= job.memory)
        ready = 0;
    if (portfolio_min(ready, ranks) == 0)
        goto done;
    for (int i = 0; i < 5; i++) {
        buffers[i] = rank ? malloc(lengths[i] ? lengths[i] : 1) : (void *)source[i];
        if (lengths[i] && !buffers[i])
            ready = 0;
    }
    if (portfolio_min(ready, ranks) == 0)
        goto done;
    for (int i = 0; i < 5; i++)
        portfolio_broadcast(buffers[i], lengths[i], ranks);
    uint64_t now = ccubes_monotonic_nanoseconds(), remaining = deadline > now ? deadline - now : 0;
    portfolio_broadcast(&remaining, sizeof(remaining), ranks);
    if (!remaining)
        goto done;
    uint64_t elapsed = now - begun;
    portfolio_broadcast(&elapsed, sizeof(elapsed), ranks);
    job.local_origin = rank ? ccubes_monotonic_nanoseconds() - elapsed : begun;
    ProgressiveNativeFeasibilityJumpOptions o;
    progressive_native_feasibility_jump_options_default(&o);
    o.budget_mode = PROGRESSIVE_RWLS_BUDGET_WALL;
    o.sustained_until_deadline = true;
    o.deadline_nanoseconds = rank ? ccubes_monotonic_nanoseconds() + remaining : deadline;
    o.sustained_patience_seconds = patience;
    if (rank)
        job.memory -= replica_bytes;
    if (local)
        job.memory /= local;
    if (!job.memory)
        job.memory = 1; /* Zero in RWLS means unlimited. */
    ccubes_run_local_groups(&job, first, local, buffers[0], buffers[1], buffers[2], buffers[3],
                            buffers[4], &o, result);
    int best = job.start_size, index = -1;
    int64_t literals = job.start_literals;
    uint64_t productive = 0, iterations = 0, priced = 0, added = 0, workers = 0, families = 0,
             roles[RWLS_GROUP_ROLE_COUNT] = {0}, repairs = 0, repair_proofs = 0;
    for (int i = 0; i < local; i++) {
        roles[result[i].role]++;
        workers += result[i].workers;
        families += result[i].families;
        productive += result[i].workers > 0;
        iterations += result[i].iterations;
        priced += result[i].priced;
        added += result[i].added;
        repairs += result[i].repair_attempts;
        repair_proofs += result[i].repair_proofs;
        if (!result[i].patterns || result[i].size > best)
            continue;
        int64_t cost = 0;
        for (size_t j = 0; j < (size_t)result[i].size * job.inputs; j++)
            cost += result[i].patterns[j] != 0;
        if (result[i].size < best || cost < literals) {
            best = result[i].size;
            literals = cost;
            index = i;
        }
    }
    winner.groups = (int)portfolio_sum(productive, ranks);
    winner.iterations = portfolio_sum(iterations, ranks);
    winner.workers = (int)portfolio_sum(workers, ranks);
    winner.families = (int)portfolio_sum(families, ranks);
    priced = portfolio_sum(priced, ranks);
    added = portfolio_sum(added, ranks);
    int global_best = (int)portfolio_min(best, ranks);
    int64_t global_literals = portfolio_min(best == global_best ? literals : INT64_MAX, ranks);
    int peer = (int)portfolio_min(
        index >= 0 && best == global_best && literals == global_literals ? rank : INT_MAX, ranks);
    repairs = portfolio_sum(repairs, ranks);
    repair_proofs = portfolio_sum(repair_proofs, ranks);
    for (int i = 0; i < RWLS_GROUP_ROLE_COUNT; i++)
        roles[i] = portfolio_sum(roles[i], ranks);
    int64_t first_best = INT64_MAX;
    for (int i = 0; i < local; i++)
        if (result[i].patterns && result[i].size == global_best) {
            int64_t us = (int64_t)(result[i].best_seconds * 1e6);
            if (us < first_best)
                first_best = us;
        }
    first_best = portfolio_min(first_best, ranks);
    if (!rank)
        fprintf(stderr,
                "CCUBES_RWLS_PORTFOLIO groups=%d active=%d mixed=%" PRIu64 " current=%" PRIu64
                " pricing=%" PRIu64 " triggered=%" PRIu64 " added=%" PRIu64
                " initial=%d final=%d workers=%d families=%d first_best_seconds=%.6f\n",
                job.groups, winner.groups, roles[RWLS_GROUP_MIXED], roles[RWLS_GROUP_CURRENT],
                roles[RWLS_GROUP_PRICING], priced, added, job.start_size, global_best,
                winner.workers, winner.families, first_best == INT64_MAX ? 0. : first_best / 1e6);
    if (!rank && job.repair)
        fprintf(stderr,
                "CCUBES_NATIVE_REPAIR_PORTFOLIO hosts=%d small=%" PRIu64 " wide=%" PRIu64
                " attempts=%" PRIu64 " proofs=%" PRIu64 " initial_literals=%" PRId64
                " final_literals=%" PRId64 "\n", job.hosts, roles[RWLS_GROUP_REPAIR_SMALL],
                roles[RWLS_GROUP_REPAIR_WIDE], repairs, repair_proofs, job.start_literals,
                global_literals);
    if (peer != INT_MAX) {
        size_t bytes = (size_t)global_best * job.inputs * sizeof(int);
        if (!rank)
            winner.patterns = calloc(1, bytes);
        if (portfolio_min(rank || winner.patterns != NULL, ranks)) {
            if (!rank && !peer)
                memcpy(winner.patterns, result[index].patterns, bytes);
#ifdef CCUBES_DISCOVERY_MPI
            if (peer && (rank == peer || !rank)) {
                unsigned char *data =
                    (unsigned char *)(rank ? result[index].patterns : winner.patterns);
                while (bytes) {
                    int n = bytes > INT_MAX ? INT_MAX : (int)bytes;
                    if (rank)
                        MPI_Send(data, n, MPI_BYTE, 0, 0, ccubes_mpi_team());
                    else
                        MPI_Recv(data, n, MPI_BYTE, peer, 0, ccubes_mpi_team(), MPI_STATUS_IGNORE);
                    bytes -= n;
                    data += n;
                }
            }
#endif
            winner.size = global_best;
        }
    }
done:
    if (result)
        for (int i = 0; i < local; i++)
            free(result[i].patterns);
    free(result);
    if (rank)
        for (int i = 0; i < 5; i++)
            free(buffers[i]);
    return winner;
}
#ifdef CCUBES_DISCOVERY_MPI
void ccubes_mpi_portfolio_follow(void) {
    int ranks;
    MPI_Comm_size(ccubes_mpi_team(), &ranks);
    (void)run_portfolio_ranks((RwlsPortfolioJob){0}, NULL, NULL, NULL, NULL, NULL, ranks, 0, 0, 0);
}
#endif

static ProgressiveCoverStatus terminal_portfolio(ProgressiveNativeMaster *master,
                                                 const WeightedMMCSPreparedRows *p,
                                                 const ProgressiveCoverOptions *options,
                                                 ProgressiveCoverResult *result, uint64_t deadline,
                                                 double patience, int **selected,
                                                 int *selected_size, bool *ran) {
    int ranks = portfolio_ranks(),
        threads = ccubes_effective_thread_count(options->requested_threads);
#ifdef CCUBES_DISCOVERY_MPI
    if (ranks > 1 && (ccubes_mpi_portfolio_capacity() < RWLS_PORTFOLIO_MIN_GROUPS ||
                      (options->requested_threads > 0 &&
                       (int64_t)(options->requested_threads / 4) * ranks < RWLS_PORTFOLIO_MIN_GROUPS)))
        return PROGRESSIVE_COVER_OK;
#endif
    if (ranks == 1 && threads / RWLS_GROUP_WORKERS < RWLS_PORTFOLIO_MIN_GROUPS)
        return PROGRESSIVE_COVER_OK;
    int k = result->cardinality;
    int *ids = calloc((size_t)k, sizeof(int));
    if (!ids)
        return PROGRESSIVE_COVER_OUT_OF_MEMORY;
    if (!progressive_native_master_map_solution(master, p, k, result->solution, ids)) {
        free(ids);
        return PROGRESSIVE_COVER_SOLVER_ERROR;
    }
    RwlsPortfolioJob j = {.inputs = p->ninputs,
                          .rows = p->on_rows,
                          .off_rows = p->off_rows,
                          .words = master->words,
                          .columns = master->count,
                          .start_size = k,
                          .start_literals = native_solution_literal_count(p->ninputs, k, result->solution),
                          .max_support = master->max_support,
                          .repair = options->native_repair_pricing,
                          .memory =
                              options->memory_budget_bytes / 100 * options->batch_memory_percent,
                          .seed = progressive_column_pool_fingerprint(p)};
#ifdef CCUBES_DISCOVERY_MPI
    if (ranks > 1) {
        j.hosts = ccubes_mpi_portfolio_hosts();
        ccubes_mpi_portfolio_start();
    }
#endif
    PortfolioWinner w =
        run_portfolio_ranks(j, p->on_bits, p->off_bits, master->coverage, master->patterns, ids,
                            ranks, deadline, options->requested_threads, patience);
    *ran = w.groups > 0;
    if (*ran) {
        result->native_feasibility_jump_runs++;
        result->native_feasibility_jump_iterations += w.iterations;
        if (result->native_feasibility_jump_threads_used < w.workers)
            result->native_feasibility_jump_threads_used = w.workers;
        if (result->native_feasibility_jump_logical_family_states < w.families)
            result->native_feasibility_jump_logical_family_states = w.families;
    }
    if (!w.patterns) {
        free(ids);
        return PROGRESSIVE_COVER_OK;
    }
    ProgressiveCoverStatus st = PROGRESSIVE_COVER_OUT_OF_MEMORY;
    int *solution = calloc((size_t)w.size * j.inputs, sizeof(int));
    uint64_t *mask = calloc((size_t)j.words, sizeof(uint64_t));
    if (!solution || !mask)
        goto clean;
    for (int c = 0; c < w.size; c++)
        for (int b = 0; b < j.inputs; b++)
            solution[(size_t)b * w.size + c] = w.patterns[(size_t)c * j.inputs + b];
    st = PROGRESSIVE_COVER_SOLVER_ERROR;
    if (!progressive_solution_is_valid_prepared(p, w.size, solution))
        goto clean;
    for (int c = 0; c < w.size; c++) {
        int *pattern = w.patterns + (size_t)c * j.inputs;
        bool inserted;
        if (progressive_native_master_find_pattern(master, pattern, &ids[c]))
            continue;
        if (!progressive_pattern_coverage_prepared(p, pattern, mask))
            goto clean;
        if (progressive_native_master_insert(master, mask, pattern, &inserted) !=
            PROGRESSIVE_NATIVE_MASTER_OK) {
            st = PROGRESSIVE_COVER_OUT_OF_MEMORY;
            goto clean;
        }
    }
    if (!progressive_native_master_map_solution(master, p, w.size, solution, ids))
        goto clean;
    if (master->count != j.columns) {
        result->restricted_master_optimal = false;
        result->restricted_bound_columns = 0;
        result->integer_best_bound = NAN;
        result->integer_mip_gap = NAN;
        result->lp_objective = NAN;
    }
    st = adopt_incumbent(j.inputs, p, options, result, w.size, PROGRESSIVE_INCUMBENT_PRICED_MASTER,
                         solution);
    solution = NULL; /* adopt_incumbent takes ownership on every return path. */
    if (st == PROGRESSIVE_COVER_OK) {
        free(*selected);
        *selected = ids;
        ids = NULL;
        *selected_size = w.size;
    }
clean:
    free(solution);
    free(mask);
    free(w.patterns);
    free(ids);
    return st;
}
