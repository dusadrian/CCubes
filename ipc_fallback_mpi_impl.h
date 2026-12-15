/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE.
   Included in lagrangian.c in the pthread-enabled discovery MPI build. */

#include "ipc_discovery_mpi.h"

typedef struct {
    int rows, cols, target, forced_len, threads;
    int has_scores, has_weights, has_proof;
    int64_t root_value;
    uint64_t entries;
    long limit;
    int adaptive;
} FallbackJob;

typedef struct {
    FallbackJob job;
    IpcFallbackBudget *budget; /* coordinator only */
    FallbackShare share;
    int **row_cols, **col_rows, *row_counts, *col_counts, *forced;
    double *scores, *weights;
    LagrRootBound proof;
    int *solution, terms, found, aborted;
    long visited, activity[2];
    int winner;
    uint64_t deadline;
} FallbackRank;

static void fallback_bcast(void *data, size_t bytes, int root) {
    unsigned char *p = data;
    while (bytes) {
        int count = bytes > INT_MAX ? INT_MAX : (int)bytes;
        MPI_Bcast(p, count, MPI_BYTE, root, ccubes_mpi_team());
        p += count;
        bytes -= count;
    }
}

static bool fallback_take_credit(FallbackShare *share) {
    for (;;) {
        long left = atomic_load_explicit(&share->credits, memory_order_relaxed);
        while (left > 0) {
            if (atomic_compare_exchange_weak_explicit(&share->credits, &left, left - 1,
                    memory_order_relaxed, memory_order_relaxed)) return true;
        }
        pthread_mutex_lock(&share->mutex);
        while (!share->stop && !atomic_load_explicit(&share->credits, memory_order_relaxed)) {
            if (!share->waiting) {
                share->waiting = true;
                pthread_cond_broadcast(&share->changed);
            }
            pthread_cond_wait(&share->changed, &share->mutex);
        }
        bool stop = share->stop;
        pthread_mutex_unlock(&share->mutex);
        if (stop) return false;
    }
}

static void *fallback_search_rank(void *arg) {
    FallbackRank *r = arg;
    FallbackJob *j = &r->job;
    fallback_share = &r->share;
    r->found = lagr_bounded_cover_search(j->rows, j->cols, r->col_rows, r->col_counts,
        r->row_cols, r->row_counts, r->scores, r->weights, NULL, r->forced, j->forced_len,
        j->target, j->adaptive ? LONG_MAX : j->limit, 1, r->solution, &r->terms, &r->aborted, &r->visited,
        r->deadline, j->threads, 0, NULL, j->has_proof ? &r->proof : NULL);
    fallback_share = NULL;
    pthread_mutex_lock(&r->share.mutex);
    r->share.finished = true;
    pthread_cond_broadcast(&r->share.changed);
    pthread_mutex_unlock(&r->share.mutex);
    return NULL;
}

/* All MPI calls stay on the main thread. A local DFS that uses its grant
   sleeps in place, keeping its stack and the local pool's unvisited tasks.
   Completed ranks give back unused credit. All ranks compute the same next
   grants from the collective status, including ranks with no work left. */
static void fallback_schedule(FallbackRank *r, long *status) {
    FallbackShare *s = &r->share;
    long available = r->job.limit;
    for (;;) {
        pthread_mutex_lock(&s->mutex);
        while (!s->finished && !s->waiting)
            pthread_cond_wait(&s->changed, &s->mutex);
        long state[3] = {!s->finished, s->finished && (r->found || r->aborted), 0};
        if (r->budget && r->budget->bonus_deadline &&
            lagr_monotonic_nanoseconds() >= r->budget->bonus_deadline)
            state[1] = 1;
        if (s->finished) state[2] = atomic_exchange(&s->credits, 0);
        pthread_mutex_unlock(&s->mutex);
        MPI_Allgather(state, 3, MPI_LONG, status, 3, MPI_LONG, ccubes_mpi_team());
        int ordinal = 0, pending = 0;
        bool stop = false;
        for (int i = 0; i < s->ranks; ++i) {
            long *peer = status + (size_t)i * 3;
            if (peer[0]) {
                ++pending;
                if (i < s->rank) ++ordinal;
            }
            stop |= peer[1] != 0;
            available += peer[2];
        }
        if (r->job.adaptive && pending && !stop && !available) {
            long bonus = s->rank == 0 ? ipc_fallback_bonus(r->budget, lagr_monotonic_nanoseconds()) : 0;
            MPI_Bcast(&bonus, 1, MPI_LONG, 0, ccubes_mpi_team());
            available = bonus;
        }
        stop |= !pending || !available;
        long grant = 0;
        if (!stop) {
            /* Limit the interval between collective winner/deadline checks. */
            long chunk = 32L * POLISH_NODE_BATCH;
            long each = available / pending;
            long extras = each < chunk ? available % pending : 0;
            if (each > chunk) each = chunk;
            if (state[0]) grant = each + (ordinal < extras);
            available -= each * pending + extras;
        }
        pthread_mutex_lock(&s->mutex);
        if (grant) {
            atomic_fetch_add(&s->credits, grant);
            s->waiting = false;
        }
        s->stop = stop;
        pthread_cond_broadcast(&s->changed);
        pthread_mutex_unlock(&s->mutex);
        if (stop) return;
    }
}

/* Broadcast the restricted row incidence lists once per target. Column IDs
   keep their original chart numbering. Rebuild the transpose in linear time
   on each rank; all ranks then use the same ordering and forcing decisions. */
static void fallback_collective(FallbackRank *r, int **root_rows) {
    FallbackJob *j = &r->job;
    FallbackShare *s = &r->share;
    MPI_Comm_rank(ccubes_mpi_team(), &s->rank);
    MPI_Comm_size(ccubes_mpi_team(), &s->ranks);
    bool follower = s->rank != 0;
    fallback_bcast(j, sizeof(*j), 0);
    size_t n = j->entries;
    if (follower) {
        r->row_counts = calloc(j->rows, sizeof(int));
        r->forced = calloc(j->forced_len ? j->forced_len : 1, sizeof(int));
        if (j->has_proof) {
            r->proof.value = j->root_value;
            r->proof.valid = 1;
            r->proof.cost = calloc(j->cols, sizeof(*r->proof.cost));
            r->proof.row_weight = calloc(j->rows, sizeof(*r->proof.row_weight));
        }
        if (j->has_scores) r->scores = calloc(j->cols, sizeof(double));
        if (j->has_weights) r->weights = calloc(j->cols, sizeof(double));
        r->solution = calloc(j->target, sizeof(int));
    }
    r->col_counts = calloc(j->cols, sizeof(int));
    r->row_cols = calloc(j->rows, sizeof(int *));
    r->col_rows = calloc(j->cols, sizeof(int *));
    int *forward = calloc(n ? n : 1, sizeof(int));
    int *reverse = calloc(n ? n : 1, sizeof(int));
    long *status = calloc((size_t)s->ranks * 3, sizeof(long));
    int ready = r->col_counts && r->row_counts && r->col_rows && r->row_cols &&
        (!j->forced_len || r->forced) && r->solution && forward && reverse && status &&
        (!j->has_proof || (r->proof.cost && r->proof.row_weight)) &&
        (!j->has_scores || r->scores) && (!j->has_weights || r->weights);
    MPI_Allreduce(MPI_IN_PLACE, &ready, 1, MPI_INT, MPI_MIN, ccubes_mpi_team());
    if (!ready) {
        r->aborted = 1;
        goto cleanup;
    }
    fallback_bcast(r->row_counts, (size_t)j->rows * sizeof(int), 0);
    size_t offset = 0;
    for (int row = 0; row < j->rows; ++row) {
        r->row_cols[row] = forward + offset;
        if (!follower && r->row_counts[row])
            memcpy(forward + offset, root_rows[row], (size_t)r->row_counts[row] * sizeof(int));
        offset += r->row_counts[row];
    }
    fallback_bcast(forward, n * sizeof(int), 0);
    fallback_bcast(r->forced, (size_t)j->forced_len * sizeof(int), 0);
    if (j->has_proof) {
        fallback_bcast(r->proof.cost, (size_t)j->cols * sizeof(*r->proof.cost), 0);
        fallback_bcast(r->proof.row_weight, (size_t)j->rows * sizeof(*r->proof.row_weight), 0);
    }
    if (j->has_scores) fallback_bcast(r->scores, (size_t)j->cols * sizeof(double), 0);
    if (j->has_weights) fallback_bcast(r->weights, (size_t)j->cols * sizeof(double), 0);
    for (size_t i = 0; i < n; ++i) ++r->col_counts[forward[i]];
    offset = 0;
    for (int c = 0; c < j->cols; ++c) {
        r->col_rows[c] = reverse + offset;
        offset += r->col_counts[c];
        r->col_counts[c] = 0;
    }
    for (int row = 0; row < j->rows; ++row) {
        for (int i = 0; i < r->row_counts[row]; ++i) {
            int c = r->row_cols[row][i];
            r->col_rows[c][r->col_counts[c]++] = row;
        }
    }

    /* Relative deadlines only: monotonic clocks on different hosts do not
       share an epoch. Charge setup/communication to the caller's deadline. */
    uint64_t origin = lagr_monotonic_nanoseconds(), remaining = UINT64_MAX;
    MPI_Barrier(ccubes_mpi_team());
    if (!follower && r->deadline) {
        uint64_t now = lagr_monotonic_nanoseconds();
        remaining = r->deadline > now ? r->deadline - now : 0;
    }
    fallback_bcast(&remaining, sizeof(remaining), 0);
    if (follower && remaining != UINT64_MAX) r->deadline = origin + remaining;

    atomic_init(&s->credits, 0);
    pthread_t worker;
    bool mutex_ok = pthread_mutex_init(&s->mutex, NULL) == 0;
    bool cond_ok = mutex_ok && pthread_cond_init(&s->changed, NULL) == 0;
    bool launched = cond_ok && pthread_create(&worker, NULL, fallback_search_rank, r) == 0;
    ready = launched;
    MPI_Allreduce(MPI_IN_PLACE, &ready, 1, MPI_INT, MPI_MIN, ccubes_mpi_team());
    if (ready) fallback_schedule(r, status);
    if (launched) {
        pthread_mutex_lock(&s->mutex);
        s->stop = true;
        pthread_cond_broadcast(&s->changed);
        pthread_mutex_unlock(&s->mutex);
        pthread_join(worker, NULL);
    }
    if (!launched) r->aborted = 1;
    if (cond_ok) pthread_cond_destroy(&s->changed);
    if (mutex_ok) pthread_mutex_destroy(&s->mutex);

    int best[2] = {r->found ? r->terms : INT_MAX, s->rank};
    MPI_Allreduce(MPI_IN_PLACE, best, 1, MPI_2INT, MPI_MINLOC, ccubes_mpi_team());
    r->activity[0] = r->visited > 0;
    r->activity[1] = s->active_workers;
    MPI_Allreduce(MPI_IN_PLACE, r->activity, 2, MPI_LONG, MPI_SUM, ccubes_mpi_team());
    MPI_Allreduce(MPI_IN_PLACE, &r->visited, 1, MPI_LONG, MPI_SUM, ccubes_mpi_team());
    MPI_Allreduce(MPI_IN_PLACE, &r->aborted, 1, MPI_INT, MPI_MAX, ccubes_mpi_team());
    r->found = best[0] != INT_MAX;
    if (r->found) {
        r->winner = best[1];
        r->terms = best[0];
        fallback_bcast(r->solution, (size_t)r->terms * sizeof(int), best[1]);
        r->aborted = 0;
    }

cleanup:
    free(forward); free(reverse); free(status);
    free(r->col_counts); free(r->col_rows); free(r->row_cols);
    if (follower) {
        free(r->proof.cost); free(r->proof.row_weight);
        free(r->row_counts); free(r->scores); free(r->weights); free(r->forced); free(r->solution);
    }
}

void ccubes_mpi_fallback_follow(void) {
    FallbackRank r = {0};
    fallback_collective(&r, NULL);
}

static int fallback_mpi_decide(const PIChartView *chart, int **core, int *degrees,
    const double *scores, const double *weights, int *forced, int forced_len,
    int target, long limit, uint64_t deadline, int *out, int *terms, int *aborted, long *nodes,
    IpcFallbackBudget *budget, const LagrRootBound *proof) {
    bool has_proof = proof && proof->valid && proof->cost && proof->row_weight;
    FallbackRank r = {
        .budget = budget,
        .proof = has_proof ? *proof : (LagrRootBound){0},
        .job = {.rows = chart->rows, .cols = chart->cols, .target = target,
            .forced_len = forced_len, .limit = limit, .adaptive = budget != NULL, .threads = ccubes_thread_count(),
            .has_proof = has_proof, .root_value = has_proof ? proof->value : 0,
            .has_scores = scores != NULL, .has_weights = weights != NULL},
        .scores = (double *)scores, .weights = (double *)weights, .forced = forced,
        .solution = out, .row_counts = degrees, .deadline = deadline
    };
    for (int i = 0; i < chart->rows; ++i) r.job.entries += degrees[i];
    ccubes_mpi_fallback_start();
    fallback_collective(&r, core);
    if (r.found && (r.terms > target || !cover_is_feasible(chart, out, r.terms))) {
        r.found = 0;
        r.aborted = 1;
    }
    fprintf(stderr,
        "CCUBES_MPI_FALLBACK target=%d ranks=%d active_ranks=%ld active_workers=%ld "
        "budget=%ld nodes=%ld winner_rank=%d status=%s\n",
        target, r.share.ranks, r.activity[0], r.activity[1], limit + (budget ? budget->bonus_nodes : 0), r.visited,
        r.found ? r.winner : -1, r.found ? "found" : r.aborted ? "incomplete" : "exhausted");
    *terms = r.terms;
    *nodes = r.visited;
    *aborted = r.aborted;
    return r.found;
}
