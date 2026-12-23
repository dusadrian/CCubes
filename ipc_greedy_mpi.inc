/* Included only in the experimental MPI build. Rank zero prepares each batch
 * and owns the master. Ranks construct disjoint slots of the batch. */
#include "ipc_discovery_mpi.h"
#include "ipc_fallback_mpi.h"
#include "ipc_rwls_mpi.h"
#include <stdio.h>

static MPI_Comm output_team;

MPI_Comm ccubes_mpi_team(void) {
    return output_team;
}

typedef struct {
    int candidates, anchors, variants, beam, inputs, on, off, on_words;
    int off_words, support, threads, cleanup;
    double weight, threshold, tolerance;
    int restricted;
} GreedyMPIWork;

static void greedy_mpi_require(bool ok) {
    if (!ok) {
        fprintf(stderr, "Distributed greedy pricing failed\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
        abort();
    }
}

static int greedy_mpi_bytes(size_t count, size_t size) {
    greedy_mpi_require(count <= (size_t)INT_MAX / size);
    return (int)(count * size);
}

static void greedy_mpi_bcast(const void *data, size_t count, size_t size) {
    if (count)
        MPI_Bcast((void *)data, greedy_mpi_bytes(count, size), MPI_BYTE, 0, ccubes_mpi_team());
}

/* Ranks exchange the same contiguous arrays in the same sequence. The
 * coordinator's original compaction/fold retains global slot order. */
/* Mark the boundaries of one LUT seed on the existing follower loop.
 * Count completed candidate slots separately from configured capacity. */
enum { LUT_BEGIN = -6, LUT_END = -7 };
static struct {
    int active, sequence, peak;
    unsigned long long batches, slots, recovery;
} lut_mpi_stats;

static void lut_boundary(int command, int threads) {
    int rank, size;
    MPI_Comm_rank(output_team, &rank);
    MPI_Comm_size(output_team, &size);
    greedy_mpi_require(output_team == MPI_COMM_WORLD);
    if (command == LUT_BEGIN) {
        greedy_mpi_require(!lut_mpi_stats.active);
        ccubes_set_thread_count(threads);
        int available = ccubes_thread_count(), minimum;
        MPI_Allreduce(&available, &minimum, 1, MPI_INT, MPI_MIN, output_team);
        if (minimum != threads && rank == 0)
            fprintf(stderr, "LUT MPI requested %d threads per rank, minimum capacity %d\n",
                    threads, minimum);
        greedy_mpi_require(minimum == threads);
        lut_mpi_stats.active = 1;
        lut_mpi_stats.peak = 0;
        lut_mpi_stats.sequence++;
        lut_mpi_stats.batches = lut_mpi_stats.slots = lut_mpi_stats.recovery = 0;
        if (rank == 0)
            fprintf(stderr, "LUT_MPI_BEGIN seed=%d ranks=%d threads=%d outputs=1\n",
                    lut_mpi_stats.sequence, size, minimum);
    } else {
        greedy_mpi_require(lut_mpi_stats.active);
        fprintf(stderr, "LUT_MPI_WORK seed=%d rank=%d batches=%llu slots=%llu recovery_calls=%llu peak_pricing_threads=%d\n",
                lut_mpi_stats.sequence, rank, lut_mpi_stats.batches,
                lut_mpi_stats.slots, lut_mpi_stats.recovery, lut_mpi_stats.peak);
        lut_mpi_stats.active = 0;
    }
}

void ccubes_mpi_lut_begin(int threads) {
    GreedyMPIWork marker = {.candidates = LUT_BEGIN, .threads = threads};
    greedy_mpi_bcast(&marker, 1, sizeof(marker));
    lut_boundary(LUT_BEGIN, threads);
}

void ccubes_mpi_lut_end(void) {
    GreedyMPIWork marker = {.candidates = LUT_END};
    greedy_mpi_bcast(&marker, 1, sizeof(marker));
    lut_boundary(LUT_END, 0);
}

static int construct_slots(uint64_t begin, uint64_t end, int threads, bool strided,
                           ccubes_range_worker worker, void *data) {
    int used=0;
    int ok=ccubes_parallel_for_counted(begin,end,threads,strided,worker,data,&used);
    if (ok && lut_mpi_stats.active) {
        ++lut_mpi_stats.batches;
        lut_mpi_stats.slots+=end-begin;
        if (used>lut_mpi_stats.peak) lut_mpi_stats.peak=used;
    }
    return ok;
}

static void greedy_mpi_results(GreedyWorkerContext *context, int split, int end,
                               int rank, bool coordinator) {
    size_t count = (size_t)(end - split);
#define TRANSFER(array, width) do { \
    size_t stride = (size_t)(width); \
    int bytes = greedy_mpi_bytes(count * stride, sizeof(*(array))); \
    void *data = (array) + (size_t)split * stride; \
    if (coordinator) MPI_Recv(data, bytes, MPI_BYTE, rank, 0, ccubes_mpi_team(), MPI_STATUS_IGNORE); \
    else MPI_Send(data, bytes, MPI_BYTE, 0, 0, ccubes_mpi_team()); \
} while (0)
    TRANSFER(context->attempted, 1);
    TRANSFER(context->valid, 1);
    TRANSFER(context->literal_evaluations, 1);
    TRANSFER(context->batch->weights, 1);
    TRANSFER(context->batch->anchors, 1);
    TRANSFER(context->batch->support_sizes, 1);
    TRANSFER(context->batch->vertices, context->ninputs);
    TRANSFER(context->batch->coverage, context->on_words);
#undef TRANSFER
}

static int greedy_parallel_construct(
    uint64_t start, uint64_t end, int threads, bool strided,
    ccubes_range_worker worker, void *data
) {
    GreedyWorkerContext *context = data;
    int size;
    MPI_Comm_size(ccubes_mpi_team(), &size);
    /* An absolute monotonic deadline is local to each host. Leave existing
     * timed calls on the coordinator. Native discovery batches are atomic. */
    if (size == 1 || end < 2 || context->deadline_nanoseconds)
        return size==1 ? construct_slots(start,end,threads,strided,worker,data)
                       : ccubes_parallel_for(start,end,threads,strided,worker,data);
    greedy_mpi_require(start == 0 && end == (uint64_t)context->candidate_count);
    GreedyMPIWork job = {
        context->candidate_count, context->anchor_count, context->variants_per_anchor,
        context->prefix_beam_width, context->ninputs, context->on_rows, context->off_rows,
        context->on_words, context->off_words, context->max_support, threads,
        context->cleanup_prefix != NULL, context->initial_weight, context->threshold,
        context->tolerance, context->prepared->polarity != NULL
    };
    const double started = MPI_Wtime();
    greedy_mpi_bcast(&job, 1, sizeof(job));
    greedy_mpi_bcast(context->pi->ON_set, (size_t)job.on * job.inputs, sizeof(int));
    greedy_mpi_bcast(context->prepared->on_columns, (size_t)job.on_words * job.inputs, sizeof(uint64_t));
    greedy_mpi_bcast(context->prepared->off_columns, (size_t)job.off_words * job.inputs, sizeof(uint64_t));
    greedy_mpi_bcast(context->row_weights, job.on, sizeof(double));
    greedy_mpi_bcast(context->root_scores, (size_t)job.inputs * 2, sizeof(GreedyRootScore));
    greedy_mpi_bcast(context->anchors, job.anchors, sizeof(GreedyAnchor));
    greedy_mpi_bcast(context->prefix_beam_vertices, (size_t)job.anchors * job.beam, sizeof(int));
    if (job.restricted)
        greedy_mpi_bcast(context->prepared->polarity, job.inputs, 1);
    const int split = job.candidates / size;
    const double dispatched = MPI_Wtime();
    greedy_mpi_require(construct_slots(0,(uint64_t)split,threads,strided,worker,data));
    const double local_done = MPI_Wtime();
    for (int rank = 1; rank < size; ++rank)
        greedy_mpi_results(context, (int)((int64_t)job.candidates * rank / size),
                           (int)((int64_t)job.candidates * (rank + 1) / size), rank, true);
    fprintf(stderr, "CCUBES_MPI_DISCOVERY candidates=%d local=%d remote=%d "
            "dispatch_seconds=%.6f local_seconds=%.6f gather_seconds=%.6f seconds=%.6f\n",
            job.candidates, split, job.candidates - split, dispatched - started,
            local_done - dispatched, MPI_Wtime() - local_done, MPI_Wtime() - started);
    return 1;
}

static void *greedy_mpi_alloc(size_t count, size_t size) {
    greedy_mpi_bytes(count, size);
    void *data = calloc(count ? count : 1, size);
    greedy_mpi_require(data != NULL);
    return data;
}

extern void ccubes_mpi_exact_follow(void);

void ccubes_mpi_exact_start(void) {
    GreedyMPIWork marker = {.candidates = -1};
    greedy_mpi_bcast(&marker, 1, sizeof(marker));
}

/* Only the team leader's main thread can issue commands to the follower loop. */
static _Thread_local int discovery_ranks;
#ifdef CCUBES_RWLS_PORTFOLIO
extern int ccubes_portfolio_cpu_ids(int *, int);
extern int ccubes_portfolio_bind_rank(const int *, int);
static int portfolio_thread_limit, portfolio_capacity, portfolio_hosts, portfolio_host_leader;
static int world_capacity, world_hosts;
int ccubes_mpi_portfolio_host_leader(void) { return portfolio_host_leader; }
int ccubes_mpi_portfolio_hosts(void) { return portfolio_hosts; }
int ccubes_mpi_portfolio_threads(void) { return portfolio_thread_limit; }
int ccubes_mpi_portfolio_capacity(void) { return portfolio_capacity; }

/* Count each available CPU once on its host, including overlapping rank masks.
   Block-bound Slurm tasks retain their exact CPU sets. */
static void portfolio_discover_capacity(void) {
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    int local_rank, peers;
    MPI_Comm_rank(node, &local_rank);
    MPI_Comm_size(node, &peers);
    int count = ccubes_portfolio_cpu_ids(NULL, 0), width = count, known = count != 0;
    MPI_Allreduce(MPI_IN_PLACE, &width, 1, MPI_INT, MPI_MAX, node);
    MPI_Allreduce(MPI_IN_PLACE, &known, 1, MPI_INT, MPI_MIN, node);
    if (known) {
        int *all = calloc((size_t)width * peers, sizeof(int)),
            *ids = calloc((size_t)width, sizeof(int));
        int ok = all && ids;
        if (ok) {
            for (int i = 0; i < width; i++)
                ids[i] = -1;
            ok = ccubes_portfolio_cpu_ids(ids, width) == count;
        }
        MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, node);
        if (ok) {
            MPI_Allgather(ids, width, MPI_INT, all, width, MPI_INT, node);
            int maximum = -1;
            for (size_t i = 0; i < (size_t)peers * width; i++)
                if (all[i] > maximum)
                    maximum = all[i];
            int *next = calloc(peers, sizeof(int));
            ok = next != NULL;
            if (ok) {
                int take = 0, rotation = 0;
                for (int cpu = 0; cpu <= maximum; cpu++) {
                    int owner = -1;
                    for (int j = 0; j < peers; j++) {
                        int rank = (rotation + j) % peers;
                        const int *list = all + (size_t)rank * width;
                        while (next[rank] < width && list[next[rank]] >= 0 &&
                               list[next[rank]] < cpu)
                            next[rank]++;
                        if (next[rank] < width && list[next[rank]] == cpu) {
                            owner = rank;
                            break;
                        }
                    }
                    if (owner >= 0) {
                        rotation = (owner + 1) % peers;
                        if (owner == local_rank)
                            ids[take++] = cpu;
                    }
                }
                portfolio_thread_limit = ccubes_portfolio_bind_rank(ids, take);
            }
            free(next);
        }
        free(all);
        free(ids);
    } else
        portfolio_thread_limit = ccubes_available_thread_count() / peers;
    MPI_Comm_rank(MPI_COMM_WORLD, &portfolio_host_leader);
    MPI_Bcast(&portfolio_host_leader, 1, MPI_INT, 0, node);
    MPI_Comm_free(&node);
    int leader = local_rank == 0;
    MPI_Allreduce(&leader, &portfolio_hosts, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    int groups = portfolio_thread_limit / 4;
    MPI_Allreduce(&groups, &portfolio_capacity, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
}
void ccubes_mpi_portfolio_start(void) {
    GreedyMPIWork marker = {.candidates = -4};
    greedy_mpi_bcast(&marker, 1, sizeof(marker));
}
extern void ccubes_mpi_portfolio_follow(void);
#endif
int ccubes_mpi_rwls_ranks(void) {
    return discovery_ranks > 0 ? discovery_ranks : 1;
}

void ccubes_mpi_rwls_start(void) {
    if (lut_mpi_stats.active) lut_mpi_stats.recovery++;
    GreedyMPIWork marker = {.candidates = -3};
    greedy_mpi_bcast(&marker, 1, sizeof(marker));
}

#ifdef HAVE_PTHREAD
int ccubes_mpi_fallback_ranks(void) { return discovery_ranks; }

void ccubes_mpi_fallback_start(void) {
    GreedyMPIWork marker = {.candidates = -2};
    greedy_mpi_bcast(&marker, 1, sizeof(marker));
}
#endif

static void greedy_mpi_follow(int rank, int size);

/* Team leaders are the first 'teams' global ranks. Followers keep their
 * existing command loop, scoped to one output until its leader is done. */
static void enter_output_team(int rank, int teams) {
    MPI_Comm_split(MPI_COMM_WORLD, rank % teams, rank, &output_team);
    int size;
    MPI_Comm_size(output_team, &size);
    if (rank < teams) discovery_ranks = size;
    fprintf(stderr, "CCUBES_MPI_OUTPUT_TEAM rank=%d leader=%d ranks=%d available_threads=%d\n",
            rank, rank % teams, size, ccubes_available_thread_count());
#ifdef CCUBES_RWLS_PORTFOLIO
    /* Keep the per-rank CPU sets established at startup. Count only
     * contributors to this output when checking the reserve policy. */
    world_capacity = portfolio_capacity;
    world_hosts = portfolio_hosts;
    MPI_Comm node;
    MPI_Comm_split(output_team, portfolio_host_leader, rank, &node);
    int local;
    MPI_Comm_rank(node, &local);
    MPI_Comm_free(&node);
    int counts[2] = {local == 0, portfolio_thread_limit / 4};
    MPI_Allreduce(MPI_IN_PLACE, counts, 2, MPI_INT, MPI_SUM, output_team);
    portfolio_hosts = counts[0];
    portfolio_capacity = counts[1];
#endif
}

void ccubes_mpi_begin_outputs(int teams) {
    GreedyMPIWork marker = {.candidates = -5, .anchors = teams};
    greedy_mpi_bcast(&marker, 1, sizeof(marker));
    enter_output_team(0, teams);
}

void ccubes_mpi_end_outputs(void) {
    if (discovery_ranks > 1) {
        GreedyMPIWork stop = {0};
        greedy_mpi_bcast(&stop, 1, sizeof(stop));
    }
#ifdef CCUBES_RWLS_PORTFOLIO
    portfolio_capacity = world_capacity;
    portfolio_hosts = world_hosts;
#endif
    MPI_Comm_free(&output_team);
    output_team = MPI_COMM_WORLD;
    int rank;
    MPI_Comm_rank(output_team, &rank);
    discovery_ranks = 0;
    if (!rank) MPI_Comm_size(output_team, &discovery_ranks);
}

static void greedy_mpi_follow(int rank, int size) {
    ProgressiveGreedyPriceWorkspace workspace = {0};
    for (;;) {
        GreedyMPIWork job = {0};
        greedy_mpi_bcast(&job, 1, sizeof(job));
        if (!job.candidates) break;
        if (job.candidates == LUT_BEGIN || job.candidates == LUT_END) {
            lut_boundary(job.candidates, job.threads);
            continue;
        }
        if (job.candidates == -5) {
            enter_output_team(rank, job.anchors);
            if (rank < job.anchors) {
                ccubes_mpi_receive_outputs();
            } else {
                int local_rank, local_size;
                MPI_Comm_rank(output_team, &local_rank);
                MPI_Comm_size(output_team, &local_size);
                greedy_mpi_follow(local_rank, local_size);
            }
            ccubes_mpi_end_outputs();
            continue;
        }
#ifdef CCUBES_RWLS_PORTFOLIO
        if (job.candidates == -4) {
            ccubes_mpi_portfolio_follow();
            continue;
        }
#endif
        if (job.candidates == -3) {
            if (lut_mpi_stats.active) lut_mpi_stats.recovery++;
            ccubes_mpi_rwls_follow();
            continue;
        }
#ifdef HAVE_PTHREAD
        if (job.candidates == -2) {
            ccubes_mpi_fallback_follow();
            continue;
        }
#endif
        if (job.candidates == -1) {
            ccubes_mpi_exact_follow();
            continue;
        }
        PIstorage pi = {.inputs = job.inputs, .ON_minterms = job.on, .OFF_minterms = job.off};
        WeightedMMCSPreparedRows prepared = {0};
        const int threads = ccubes_effective_thread_count(job.threads);
        greedy_mpi_require(greedy_workspace_prepare(
            &workspace, job.inputs, job.on, job.on_words, job.off_words,
            threads, job.candidates, (size_t)job.anchors * job.beam, job.cleanup));
        pi.ON_set = greedy_mpi_alloc((size_t)job.on * job.inputs, sizeof(int));
        prepared.on_columns = greedy_mpi_alloc((size_t)job.on_words * job.inputs, sizeof(uint64_t));
        prepared.off_columns = greedy_mpi_alloc((size_t)job.off_words * job.inputs, sizeof(uint64_t));
        double *weights = greedy_mpi_alloc(job.on, sizeof(double));
        greedy_mpi_bcast(pi.ON_set, (size_t)job.on * job.inputs, sizeof(int));
        greedy_mpi_bcast(prepared.on_columns, (size_t)job.on_words * job.inputs, sizeof(uint64_t));
        greedy_mpi_bcast(prepared.off_columns, (size_t)job.off_words * job.inputs, sizeof(uint64_t));
        greedy_mpi_bcast(weights, job.on, sizeof(double));
        greedy_mpi_bcast(workspace.root_scores, (size_t)job.inputs * 2, sizeof(GreedyRootScore));
        greedy_mpi_bcast(workspace.anchors, job.anchors, sizeof(GreedyAnchor));
        greedy_mpi_bcast(workspace.prefix_beam_vertices, (size_t)job.anchors * job.beam, sizeof(int));
        unsigned char *polarity = job.restricted ? greedy_mpi_alloc(job.inputs, 1) : NULL;
        if (polarity) greedy_mpi_bcast(polarity, job.inputs, 1);
        prepared.polarity = polarity;
        WeightedMMCSPriceBatch batch = {
            .capacity = job.candidates,
            .weights = greedy_mpi_alloc(job.candidates, sizeof(double)),
            .anchors = greedy_mpi_alloc(job.candidates, sizeof(int)),
            .support_sizes = greedy_mpi_alloc(job.candidates, sizeof(int)),
            .vertices = greedy_mpi_alloc((size_t)job.candidates * job.inputs, sizeof(int)),
            .coverage = greedy_mpi_alloc((size_t)job.candidates * job.on_words, sizeof(uint64_t))
        };
        GreedyWorkerContext context = {
            .pi = &pi, .prepared = &prepared, .row_weights = weights,
            .root_scores = workspace.root_scores, .anchors = workspace.anchors,
            .anchor_count = job.anchors, .variants_per_anchor = job.variants,
            .prefix_beam_width = job.beam, .prefix_beam_vertices = workspace.prefix_beam_vertices,
            .candidate_count = job.candidates, .ninputs = job.inputs, .on_rows = job.on,
            .off_rows = job.off, .on_words = job.on_words, .off_words = job.off_words,
            .max_support = job.support, .initial_weight = job.weight,
            .threshold = job.threshold, .tolerance = job.tolerance,
            .batch = &batch, .attempted = workspace.attempted, .valid = workspace.valid,
            .literal_evaluations = workspace.literal_evaluations, .remaining = workspace.remaining,
            .compatible = workspace.compatible, .blocked = workspace.blocked,
            .cleanup_prefix = workspace.cleanup_prefix, .selected = workspace.selected,
            .selection_order = workspace.selection_order
        };
        const int begin = (int)((int64_t)job.candidates * rank / size);
        const int end = (int)((int64_t)job.candidates * (rank + 1) / size);
        greedy_mpi_require(construct_slots((uint64_t)begin,(uint64_t)end,
                threads,false,greedy_construct_range,&context));
        greedy_mpi_results(&context, begin, end, rank, false);
        free(pi.ON_set);
        free(prepared.on_columns);
        free(prepared.off_columns);
        free(weights);
        free(polarity);
        free(batch.weights);
        free(batch.anchors);
        free(batch.support_sizes);
        free(batch.vertices);
        free(batch.coverage);
    }
    greedy_workspace_release(&workspace);
}

static uint64_t greedy_mpi_hash(uint64_t hash, const void *data, size_t bytes) {
    const unsigned char *p = data;
    for (size_t i = 0; i < bytes; ++i)
        hash = (hash ^ p[i]) * UINT64_C(1099511628211);
    return hash;
}

static void greedy_mpi_fingerprint(
    const WeightedMMCSPriceBatch *batch, int inputs, int words,
    const ProgressiveGreedyPriceStats *stats
) {
    uint64_t hash = UINT64_C(14695981039346656037);
    const size_t count = (size_t)batch->count;
    hash = greedy_mpi_hash(hash, batch->weights, count * sizeof(double));
    hash = greedy_mpi_hash(hash, batch->anchors, count * sizeof(int));
    hash = greedy_mpi_hash(hash, batch->support_sizes, count * sizeof(int));
    for (size_t slot = 0; slot < count; ++slot)
        hash = greedy_mpi_hash(hash, batch->vertices + slot * inputs,
                               (size_t)batch->support_sizes[slot] * sizeof(int));
    hash = greedy_mpi_hash(hash, batch->coverage, count * words * sizeof(uint64_t));
    fprintf(stderr, "CCUBES_MPI_BATCH count=%d hash=%016llx anchors=%llu "
            "literals=%llu scout_literals=%llu\n", batch->count, (unsigned long long)hash,
            (unsigned long long)stats->anchors_attempted,
            (unsigned long long)stats->literal_evaluations,
            (unsigned long long)stats->scout_literal_evaluations);
}

/* main.c is compiled with its entry point renamed in this isolated build. */
extern int ccubes_mpi_main(int argc, char **argv);
int main(int argc, char **argv) {
    int provided, rank, size;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    output_team = MPI_COMM_WORLD;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    greedy_mpi_require(size >= 1 && provided >= MPI_THREAD_FUNNELED);
#ifdef CCUBES_RWLS_PORTFOLIO
    if(size>1)portfolio_discover_capacity();
#endif
    int status = 0;
    if (rank == 0) {
        discovery_ranks = size;
        status = ccubes_mpi_main(argc, argv);
        if (size > 1) {
            GreedyMPIWork stop = {0};
            greedy_mpi_bcast(&stop, 1, sizeof(stop));
        }
    } else {
        greedy_mpi_follow(rank, size);
    }
    MPI_Finalize();
    return status;
}
