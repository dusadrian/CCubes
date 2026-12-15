/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE.
   Included by progressive_rwls.c in the discovery MPI build. */
#include "ipc_discovery_mpi.h"

typedef struct {
    int rows, words, columns, families, selected_capacity, incumbent_size;
    uint64_t entries;
    bool packed;
} RwlsMpiJob;

struct RwlsMpiTeam {
    RwlsMpiJob job;
    int rank, ranks, first, end, peak_ranks, peak_threads;
    unsigned long long rounds;
    ProgressiveNativeMaster master; /* owned by followers */
    FeasibilityJumpIncidence incidence;
    FeasibilityJumpWorker *workers;
    RwlsFamilyReport *reports;
    int *incumbent;
};

typedef struct {
    int eligible, cardinality, target_ordinal, round, threads;
    uint64_t steps, extra;
    ProgressiveNativeFeasibilityJumpOptions options;
} RwlsMpiRound;

static int rwls_family_boundary(int families, int ranks, int rank) {
    int remainder = families % ranks;
    return rank * (families / ranks) + (rank < remainder ? rank : remainder);
}

static void rwls_bcast(void *data, size_t bytes) {
    unsigned char *p = data;
    while (bytes) {
        int n = bytes > INT_MAX ? INT_MAX : (int)bytes;
        MPI_Bcast(p, n, MPI_BYTE, 0, ccubes_mpi_team());
        p += n;
        bytes -= (size_t)n;
    }
}

static void rwls_mpi_release(RwlsMpiTeam *team) {
    free(team->reports);
    if (team->rank) {
        rwls_free_workers(team->workers, team->job.families);
        destroy_incidence(&team->incidence);
        free(team->master.coverage);
        free(team->incumbent);
    }
}

/* Only coverage is needed by recovery. Send the immutable chart once.
   Both allocation barriers return every process to the command loop on failure. */
static bool rwls_mpi_open(RwlsMpiTeam *team, const ProgressiveNativeMaster *root) {
    MPI_Comm_rank(ccubes_mpi_team(), &team->rank);
    MPI_Comm_size(ccubes_mpi_team(), &team->ranks);
    RwlsMpiJob *j = &team->job;
    rwls_bcast(j, sizeof(*j));
    team->first = rwls_family_boundary(j->families, team->ranks, team->rank);
    team->end = rwls_family_boundary(j->families, team->ranks, team->rank + 1);
    int width = rwls_family_boundary(j->families, team->ranks, 1);
    team->reports = calloc((size_t)width, sizeof(*team->reports));
    size_t words = (size_t)j->columns * j->words;
    if (team->rank) {
        team->master =
            (ProgressiveNativeMaster){.rows = j->rows, .words = j->words, .count = j->columns};
        team->master.coverage = calloc(words, sizeof(uint64_t));
        team->incumbent = calloc((size_t)j->incumbent_size, sizeof(int));
    }
    int ready = team->reports && (!team->rank || (team->master.coverage && team->incumbent));
    MPI_Allreduce(MPI_IN_PLACE, &ready, 1, MPI_INT, MPI_MIN, ccubes_mpi_team());
    if (ready) {
        rwls_bcast(team->rank ? team->master.coverage : root->coverage, words * sizeof(uint64_t));
        if (team->rank && team->first < team->end) {
            if (build_incidence(&team->incidence, &team->master, j->entries, j->packed))
                team->workers =
                    rwls_make_workers(&team->master, &team->incidence, j->families, team->first,
                                      team->end, j->selected_capacity, j->incumbent_size, false);
            ready = team->workers != NULL;
        }
        MPI_Allreduce(MPI_IN_PLACE, &ready, 1, MPI_INT, MPI_MIN, ccubes_mpi_team());
    }
    if (!ready)
        rwls_mpi_release(team);
    return ready != 0;
}

/* Send scalar results together; send a selection only for a successful family.
   Family order, seeds, fixed-only retries and step remainders are global. */
static void rwls_mpi_results(RwlsMpiTeam *team, int peer, int target) {
    const bool sender = team->rank != 0;
    int first = rwls_family_boundary(team->job.families, team->ranks, peer);
    int end = rwls_family_boundary(team->job.families, team->ranks, peer + 1);
    if (first == end)
        return;
    int bytes = (int)((end - first) * sizeof(*team->reports));
    if (sender) {
        for (int i = first; i < end; ++i) {
            FeasibilityJumpWorker *w = &team->workers[i];
            team->reports[i - first] = (RwlsFamilyReport){.stats = w->stats,
                                                          .attempted = w->attempted,
                                                          .improved = w->improved,
                                                          .policy = w->state.rwls_policy};
        }
        MPI_Send(team->reports, bytes, MPI_BYTE, 0, 0, ccubes_mpi_team());
    } else {
        MPI_Recv(team->reports, bytes, MPI_BYTE, peer, 0, ccubes_mpi_team(), MPI_STATUS_IGNORE);
    }
    for (int i = first; i < end; ++i) {
        FeasibilityJumpWorker *w = &team->workers[i];
        if (!sender) {
            RwlsFamilyReport *r = &team->reports[i - first];
            w->stats = r->stats;
            w->attempted = r->attempted;
            w->improved = r->improved;
            w->state.rwls_policy = r->policy;
        }
        if (!w->improved)
            continue;
        if (sender)
            MPI_Send(w->candidate, target, MPI_INT, 0, 0, ccubes_mpi_team());
        else {
            MPI_Recv(w->candidate, target, MPI_INT, peer, 0, ccubes_mpi_team(), MPI_STATUS_IGNORE);
            w->improved = selection_is_cover(w->state.master, target, w->candidate);
        }
    }
}

static void rwls_mpi_run_round(RwlsMpiTeam *team, const RwlsMpiRound *round, int *ordinals,
                               int *incumbent, uint64_t local_deadline) {
    rwls_bcast(ordinals, (size_t)round->eligible * sizeof(int));
    rwls_bcast(incumbent, (size_t)round->cardinality * sizeof(int));
    int first = 0;
    while (first < round->eligible && ordinals[first] < team->first)
        ++first;
    int end = first;
    while (end < round->eligible && ordinals[end] < team->end)
        ++end;
    FeasibilityJumpParallelContext parallel = {
        .workers = team->workers,
        .family_ordinals = ordinals + first,
        .incumbent = incumbent,
        .incumbent_cardinality = round->cardinality,
        .options = round->options,
        .adaptive_round = round->round,
        .target_ordinal = round->target_ordinal,
        .steps_per_family = round->steps,
        .extra_steps = round->extra > (unsigned)first ? round->extra - (unsigned)first : 0};
    parallel.options.deadline_nanoseconds = local_deadline;
    if (team->rank) {
        for (int i = team->first; i < team->end; ++i)
            reset_worker_result(&team->workers[i], team->job.rows);
    }
    rwls_dispatch(&parallel, end - first, round->threads);
    if (team->rank)
        rwls_mpi_results(team, team->rank, round->cardinality - 1);
    else
        for (int peer = 1; peer < team->ranks && peer < team->job.families; ++peer)
            rwls_mpi_results(team, peer, round->cardinality - 1);
    int local[2] = {end > first, parallel.physical_threads_used}, total[2];
    MPI_Reduce(local, total, 2, MPI_INT, MPI_SUM, 0, ccubes_mpi_team());
    if (!team->rank) {
        if (total[0] > team->peak_ranks)
            team->peak_ranks = total[0];
        if (total[1] > team->peak_threads)
            team->peak_threads = total[1];
        ++team->rounds;
    }
}

static void rwls_mpi_dispatch(RwlsMpiTeam *team, FeasibilityJumpParallelContext *parallel,
                              int eligible, int threads) {
    RwlsMpiRound round = {.eligible = eligible,
                          .cardinality = parallel->incumbent_cardinality,
                          .target_ordinal = parallel->target_ordinal,
                          .round = parallel->adaptive_round,
                          .threads = threads,
                          .steps = parallel->steps_per_family,
                          .extra = parallel->extra_steps,
                          .options = parallel->options};
    round.options.observer = NULL; /* Process-local observers never cross ranks. */
    uint64_t deadline = round.options.deadline_nanoseconds;
    /* Monotonic epochs differ between machines. Transmit a remaining interval. */
    if (deadline) {
        uint64_t now = jump_monotonic_nanoseconds();
        round.options.deadline_nanoseconds = deadline > now ? deadline - now : 1;
    }
    round.options.round_deadline_nanoseconds = 0; /* round admission belongs to rank zero */
    rwls_bcast(&round, sizeof(round));
    rwls_mpi_run_round(team, &round, (int *)parallel->family_ordinals, (int *)parallel->incumbent,
                       deadline);
    parallel->physical_threads_used = team->peak_threads;
}

/* Merge the union of columns ever selected and the per-family maxima once,
   before the ordinary telemetry collector reads the coordinator's states. */
static void rwls_mpi_finish(RwlsMpiTeam *team) {
    int64_t maxima[5] = {0};
    for (int i = team->first; i < team->end; ++i) {
        FeasibilityJumpState *s = &team->workers[i].state;
        int64_t v[] = {s->distinct_selected_columns, s->maximum_row_penalty,
                       s->maximum_uncovered_gain, s->maximum_private_loss, s->rwls_step};
        for (int k = 0; k < 5; ++k)
            if (v[k] > maxima[k])
                maxima[k] = v[k];
    }
    MPI_Allreduce(MPI_IN_PLACE, maxima, 5, MPI_INT64_T, MPI_MAX, ccubes_mpi_team());
    unsigned char seen[4096];
    for (int offset = 0; offset < team->job.columns;) {
        int n = team->job.columns - offset;
        if (n > (int)sizeof(seen))
            n = sizeof(seen);
        memset(seen, 0, (size_t)n);
        for (int i = team->first; i < team->end; ++i) {
            const unsigned char *ever = team->workers[i].state.ever_selected + offset;
            for (int k = 0; k < n; ++k)
                seen[k] |= ever[k];
        }
        MPI_Reduce(seen, team->rank ? NULL : team->workers[0].state.ever_selected + offset, n,
                   MPI_UNSIGNED_CHAR, MPI_BOR, 0, ccubes_mpi_team());
        offset += n;
    }
    if (!team->rank) {
        FeasibilityJumpState *s = &team->workers[0].state;
        s->distinct_selected_columns = (int)maxima[0];
        s->maximum_row_penalty = maxima[1];
        s->maximum_uncovered_gain = maxima[2];
        s->maximum_private_loss = maxima[3];
        s->rwls_step = maxima[4];
        fprintf(
            stderr, "CCUBES_MPI_RWLS ranks=%d active_ranks=%d workers=%d families=%d rounds=%llu\n",
            team->ranks, team->peak_ranks, team->peak_threads, team->job.families, team->rounds);
    }
    rwls_mpi_release(team);
}

static void rwls_mpi_close(RwlsMpiTeam *team) {
    RwlsMpiRound stop = {0};
    rwls_bcast(&stop, sizeof(stop));
    rwls_mpi_finish(team);
}

void ccubes_mpi_rwls_follow(void) {
    RwlsMpiTeam team = {0};
    if (!rwls_mpi_open(&team, NULL))
        return;
    for (;;) {
        RwlsMpiRound round;
        rwls_bcast(&round, sizeof(round));
        if (!round.eligible)
            break;
        uint64_t span = round.options.deadline_nanoseconds, deadline = 0;
        if (span) {
            uint64_t now = jump_monotonic_nanoseconds();
            deadline = span > UINT64_MAX - now ? UINT64_MAX : now + span;
        }
        int ordinals[RWLS_MAX_LOGICAL_FAMILIES];
        rwls_mpi_run_round(&team, &round, ordinals, team.incumbent, deadline);
    }
    rwls_mpi_finish(&team);
}
