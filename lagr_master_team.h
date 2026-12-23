/* Private to lagrangian.c. */
#if defined(HAVE_PTHREAD)
typedef struct {
    pthread_t thread;
    pthread_mutex_t lock;
    pthread_cond_t change;
    bool stop;
    ccubes_range_worker run;
    int id, size;
    uint64_t items;
    void *context;
} LagrSlot;

typedef struct {
    LagrSlot *slots;
    int size;
} LagrTeam;

static _Thread_local LagrTeam *lagr_team;

static void *lagr_service(void *arg) {
    LagrSlot *slot = arg;
    pthread_mutex_lock(&slot->lock);
    for (;;) {
        while (!slot->run && !slot->stop)
            pthread_cond_wait(&slot->change, &slot->lock);
        if (slot->stop) break;
        pthread_mutex_unlock(&slot->lock);
        uint64_t first, last;
        lagr_reduction_bucket_bounds((int)slot->items, slot->size, slot->id, &first, &last);
        slot->run(first, last, 1, slot->id, slot->size, slot->context);
        pthread_mutex_lock(&slot->lock);
        slot->run = NULL;
        pthread_cond_signal(&slot->change);
    }
    pthread_mutex_unlock(&slot->lock);
    return NULL;
}

static void lagr_submit(LagrSlot *s, ccubes_range_worker run, void *ctx,
                        int items, int id, int size) {
    pthread_mutex_lock(&s->lock);
    s->context = ctx;
    s->items = items;
    s->id = id;
    s->size = size;
    s->run = run;
    pthread_cond_signal(&s->change);
    pthread_mutex_unlock(&s->lock);
}

static void lagr_join_slot(LagrSlot *s) {
    pthread_mutex_lock(&s->lock);
    while (s->run) pthread_cond_wait(&s->change, &s->lock);
    pthread_mutex_unlock(&s->lock);
}

static void lagr_team_start(LagrTeam *pool, int limit) {
    if (limit <= 1 || lagr_team) return;
    pool->slots = calloc((size_t)limit, sizeof(*pool->slots));
    if (!pool->slots) return;
    pool->size = 1; /* caller is lane zero */
    for (int i = 1; i < limit; ++i) {
        LagrSlot *s = &pool->slots[i];
        if (pthread_mutex_init(&s->lock, NULL)) break;
        if (pthread_cond_init(&s->change, NULL)) {
            pthread_mutex_destroy(&s->lock);
            break;
        }
        if (pthread_create(&s->thread, NULL, lagr_service, s)) {
            pthread_cond_destroy(&s->change);
            pthread_mutex_destroy(&s->lock);
            break;
        }
        ++pool->size;
    }
    if (pool->size > 1) lagr_team = pool;
}

static void lagr_team_finish(LagrTeam *pool) {
    if (lagr_team == pool) lagr_team = NULL;
    for (int i = 1; i < pool->size; ++i) {
        LagrSlot *s = &pool->slots[i];
        pthread_mutex_lock(&s->lock);
        s->stop = true;
        pthread_cond_signal(&s->change);
        pthread_mutex_unlock(&s->lock);
    }
    for (int i = 1; i < pool->size; ++i) {
        LagrSlot *s = &pool->slots[i];
        pthread_join(s->thread, NULL);
        pthread_cond_destroy(&s->change);
        pthread_mutex_destroy(&s->lock);
    }
    free(pool->slots);
}
#else
typedef struct { int size; } LagrTeam;
#define lagr_team_start(pool, limit) ((void)(pool))
#define lagr_team_finish(pool) ((void)(pool))
#endif

static int lagr_dispatch(int items, int threads, ccubes_range_worker worker,
                         void *context, int *actual) {
#if defined(HAVE_PTHREAD)
    if (lagr_team) {
        if (threads > lagr_team->size) threads = lagr_team->size;
        for (int i = 1; i < threads; ++i)
            lagr_submit(&lagr_team->slots[i], worker, context, items, i, threads);
        worker(0, (items - 1) / threads + 1, 1, 0, threads, context);
        for (int i = 1; i < threads; ++i) lagr_join_slot(&lagr_team->slots[i]);
        *actual = threads;
        return 1;
    }
#endif
    return ccubes_parallel_for_counted(0, (uint64_t)items, threads, false,
                                       worker, context, actual);
}

/* The first missed doubling gets one look ahead. A second miss is
 * distinguishable because the trial now exceeds twice the best width. */
static void lagr_observe(ccubes_adaptive_team *team, uint64_t elapsed) {
    bool sampling = !team->settled;
    ccubes_adaptive_team_observe(team, elapsed);
    if (sampling && team->settled &&
        team->candidate < team->limit && team->candidate == 2LL * team->best) {
        team->settled = false;
        team->candidate = team->candidate > team->limit / 2
            ? team->limit : 2 * team->candidate;
    }
}

/* Immutable logical buckets keep their arithmetic order. Start expensive
 * buckets first, with work measured by the number of incidence entries. */
typedef struct {
    int order[LAGRANGIAN_REDUCTION_BUCKET_LIMIT];
    atomic_int next;
} LagrBuckets;

static void lagr_plan_buckets(LagrBuckets *plan, int items, const int *counts) {
    int n = lagr_reduction_bucket_count(items);
    uint64_t work[LAGRANGIAN_REDUCTION_BUCKET_LIMIT];
    for (int i = 0; i < n; ++i) {
        uint64_t first, last;
        lagr_reduction_bucket_bounds(items, n, i, &first, &last);
        work[i] = last - first;
        for (uint64_t j = first; j < last; ++j) work[i] += counts[j];
        int k = i;
        while (k && work[plan->order[k-1]] < work[i]) {
            plan->order[k] = plan->order[k-1];
            --k;
        }
        plan->order[k] = i;
    }
    atomic_init(&plan->next, 0);
}

static _Thread_local LagrBuckets *lagr_col_plan, *lagr_row_plan;

static int lagr_next_bucket(LagrBuckets *plan, int count, uint64_t *start,
                             uint64_t end, uint64_t stride, int workers) {
    if (plan && workers > 1) {
        int i = atomic_fetch_add_explicit(&plan->next, 1, memory_order_relaxed);
        return i < count ? plan->order[i] : -1;
    }
    if (*start >= end) return -1;
    int i = (int)*start;
    *start += stride;
    return i;
}
