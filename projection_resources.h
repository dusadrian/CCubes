#ifndef CCUBES_PROJECTION_RESOURCES_H
#define CCUBES_PROJECTION_RESOURCES_H

#include "ccubes_threads.h"
#include <stdlib.h>

/* A scheduler may grant a smaller team than the OS affinity mask on a
 * cluster without task binding. Respect both limits in automatic mode. */
static inline int projection_thread_limit(int available) {
    const char *cpus = getenv("SLURM_CPUS_PER_TASK");
    if (cpus && getenv("SLURM_JOB_ID")) {
        char *end;
        long limit = strtol(cpus, &end, 10);
        if (*cpus && !*end && limit > 0 && limit < available) return (int)limit;
    }
    return available;
}

/* Each PI level has a different kernel cost. Time real, disjoint blocks,
 * including worker startup and join. Normalize observations by block size
 * because a wider team needs a larger sample to amortize dispatch. */
typedef struct {
    ccubes_adaptive_team local, distributed;
    uint64_t sample_per_worker, probe_ns, stable_ns, stable_cost;
    int threads, ranks;
} ProjectionResources;

/* Only carry the previous team size across levels. Per-support timings at
 * different complexities cannot be compared directly. */
static inline void projection_restart_team(ccubes_adaptive_team *team, int limit) {
    int seed = team->best;
    if (team->settled && seed > 1) {
        int lower = 1;
        while (lower <= (seed - 1) / 2) lower *= 2;
        seed = lower;
    }
    *team = (ccubes_adaptive_team){0};
    ccubes_adaptive_team_choose(team, limit, 1, limit);
    if (seed > 1 && seed <= limit) {
        team->candidate = seed;
        team->best_nanoseconds = UINT64_MAX;
    }
}

static inline void projection_begin(ProjectionResources *p, int threads, int ranks) {
    projection_restart_team(&p->local, threads);
    projection_restart_team(&p->distributed, ranks);
    p->sample_per_worker = 0;
    p->stable_ns = p->stable_cost = 0;
    p->probe_ns = 200000;
}

static inline void projection_choose(ProjectionResources *p, int threads, int ranks) {
    p->threads = ccubes_adaptive_team_choose(&p->local, threads, 1, threads);
    p->ranks = p->local.settled
        ? ccubes_adaptive_team_choose(&p->distributed, ranks, 1, ranks) : 1;
}

static inline uint64_t projection_block(const ProjectionResources *p, uint64_t remaining) {
    if (p->local.settled && p->distributed.settled) {
        uint64_t cost = p->stable_cost;
        if (!cost) cost = p->distributed.best_nanoseconds;
        if (!cost) cost = p->local.best_nanoseconds;
        if (!cost) return remaining;
        /* Confirm the short trial on a larger block, and keep observing
         * throughput as the current-level chart and lock contention grow. */
        uint64_t target = p->stable_ns ? UINT64_C(100000000) : UINT64_C(5000000);
        uint64_t count = 1 + target / cost;
        return remaining < count ? remaining : count;
    }
    uint64_t width = (uint64_t)p->threads * (uint64_t)p->ranks;
    uint64_t per = p->sample_per_worker ? p->sample_per_worker : 16;
    return remaining / width < per ? remaining : per * width;
}

static inline void projection_observe(ProjectionResources *p, uint64_t tasks, uint64_t ns) {
    if (!tasks) return;
    uint64_t cost = ns / tasks;
    if (!cost) cost = 1;
    /* Use the first block to aim for a short interval per trial, then
       keep work per worker constant across the compared team sizes. */
    if (p->local.settled && p->distributed.settled) {
        p->stable_ns += ns;
        uint64_t prior = p->stable_cost;
        p->stable_cost = cost;
        bool slower = prior && cost - cost / 3 > prior;
        if (p->stable_ns >= UINT64_C(750000000) ||
            (slower && p->stable_ns >= UINT64_C(100000000))) {
            projection_begin(p, p->local.limit, p->distributed.limit);
            p->probe_ns = UINT64_C(3000000);
        }
        return;
    }
    if (!p->sample_per_worker) {
        uint64_t per = p->probe_ns / cost / (uint64_t)p->threads / (uint64_t)p->ranks;
        p->sample_per_worker = per < 1 ? 1 : per > 1024 ? 1024 : per;
    }
    ccubes_adaptive_team_observe(p->local.settled ? &p->distributed : &p->local, cost);
}
#endif
