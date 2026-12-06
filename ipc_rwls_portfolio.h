/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#ifndef CCUBES_RWLS_PORTFOLIO_H
#define CCUBES_RWLS_PORTFOLIO_H
#include "progressive_rwls.h"

typedef enum {
    RWLS_GROUP_MIXED, RWLS_GROUP_PRICING, RWLS_GROUP_CURRENT,
    RWLS_GROUP_REPAIR_SMALL, RWLS_GROUP_REPAIR_WIDE, RWLS_GROUP_ROLE_COUNT
} RwlsGroupRole;
enum { RWLS_PORTFOLIO_MIN_GROUPS = 32, RWLS_GROUP_WORKERS = 4 };

/* Preserve the first 32 roles when more independent groups become available. */
static inline RwlsGroupRole ccubes_rwls_group_role(int ordinal) {
    const int slot = ordinal % 64;
    if (slot < RWLS_PORTFOLIO_MIN_GROUPS)
        return slot % 2 == 0 ? RWLS_GROUP_MIXED : RWLS_GROUP_PRICING;
    return slot % 4 == 0 ? RWLS_GROUP_CURRENT : RWLS_GROUP_PRICING;
}

static inline bool ccubes_rwls_repair_enabled(int hosts, int groups) {
    return hosts >= 2 && groups >= RWLS_PORTFOLIO_MIN_GROUPS;
}

static inline RwlsGroupRole ccubes_rwls_portfolio_role(int ordinal, bool repair) {
    if (repair && ordinal % 8 == 6) return RWLS_GROUP_REPAIR_SMALL;
    if (repair && ordinal % 8 == 7) return RWLS_GROUP_REPAIR_WIDE;
    return ccubes_rwls_group_role(ordinal);
}

typedef struct {
    int inputs, rows, off_rows, words, columns, max_support, start_size;
    int groups, hosts;
    int64_t start_literals;
    bool repair;
    uint64_t seed, memory, local_origin;
} RwlsPortfolioJob;

typedef struct {
    int *patterns; /* Owned, row-major, only for a strict improvement. */
    int size, priced, added;
    RwlsGroupRole role;
    int workers, families, repair_attempts, repair_proofs;
    uint64_t iterations;
    double best_seconds;
} RwlsGroupResult;

ProgressiveNativeFeasibilityJumpStatus
ccubes_rwls_local_group(const ProgressiveNativeMaster *, int, const int *,
                        const ProgressiveNativeFeasibilityJumpOptions *, bool, int **, int *,
                        ProgressiveNativeFeasibilityJumpStats *);
void ccubes_run_local_groups(const RwlsPortfolioJob *, int first, int count, const uint64_t *,
                             const uint64_t *, const uint64_t *, const int *, const int *,
                             const ProgressiveNativeFeasibilityJumpOptions *, RwlsGroupResult *);
void ccubes_mpi_portfolio_follow(void);
void ccubes_mpi_portfolio_start(void);
#endif
