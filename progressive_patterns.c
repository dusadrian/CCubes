/*
    Copyright (c) 2016–2026, Adrian Dusa
    All rights reserved.

    License: Academic Non-Commercial License (see LICENSE file for details).
    SPDX-License-Identifier: LicenseRef-ANCL-AdrianDusa
*/

#include "progressive_patterns.h"
#include "pattern_coverage.h"
#include "progressive_native_master.h"
#include "cover_validation.h"
#include "gurobi.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* For ON, a literal matches only rows it contains. For OFF, it matches
 * every row it intersects. Each source pattern occupies exactly one bit. */
typedef struct {
    int rows, words;
    uint64_t *matches;
} PatternSet;

static uint64_t row_mask(const PatternSet *set, int word) {
    int left = set->rows - 64 * word;
    return left >= 64 ? UINT64_MAX : (UINT64_C(1) << left) - 1;
}

static uint64_t *literal(const PatternSet *set, int input, int value) {
    return set->matches + ((size_t)2 * input + (value - 1)) * set->words;
}

static bool prepare_set(PatternSet *set, const int *rows, int width, bool off) {
    set->matches = calloc((size_t)2 * width * set->words, sizeof(uint64_t));
    if (!set->matches) {
        return false;
    }
    for (int r = 0; r < set->rows; ++r) {
        const int *row = rows + (size_t)r * width;
        uint64_t bit = UINT64_C(1) << (r % 64);
        for (int i = 0; i < width; ++i) {
            int v = row[i];
            if (v) {
                literal(set, i, v)[r / 64] |= bit;
            } else if (off) {
                literal(set, i, 1)[r / 64] |= bit;
                literal(set, i, 2)[r / 64] |= bit;
            }
        }
    }
    return true;
}

static bool matching_rows(const PatternSet *set, const int *cube, int width, uint64_t *bits) {
    for (int w = 0; w < set->words; ++w) {
        bits[w] = row_mask(set, w);
    }
    for (int i = 0; i < width; ++i) {
        if (!cube[i]) {
            continue;
        }
        const uint64_t *mask = literal(set, i, cube[i]);
        for (int w = 0; w < set->words; ++w) {
            bits[w] &= mask[w];
        }
    }
    for (int w = 0; w < set->words; ++w) {
        if (bits[w]) {
            return true;
        }
    }
    return false;
}

typedef struct {
    int input, value;
    double weight;
} PricedLiteral;

static int compare_literals(const void *left, const void *right) {
    const PricedLiteral *a = left, *b = right;
    if (a->weight < b->weight) {
        return -1;
    }
    if (a->weight > b->weight) {
        return 1;
    }
    if (a->input != b->input) {
        return b->input - a->input;
    }
    return a->value - b->value;
}

/* Drop literals that retain the least ON-row price first. */
static void price_literals(const PatternSet *on, int width, const double *prices,
                           PricedLiteral *rank) {
    for (int i = 0; i < width; ++i) {
        for (int v = 1; v <= 2; ++v) {
            double sum = 0;
            const uint64_t *mask = literal(on, i, v);
            for (int w = 0; w < on->words; ++w) {
                for (uint64_t bits = mask[w]; bits; bits &= bits - 1) {
                    sum += prices[64 * w + __builtin_ctzll(bits)];
                }
            }
            rank[(size_t)2 * i + v - 1] = (PricedLiteral){i, v, sum};
        }
    }
    qsort(rank, (size_t)2 * width, sizeof(*rank), compare_literals);
}

/* A suffix is the set of OFF rows still compatible with all remaining
 * literals. Together with the retained prefix it tests a deletion exactly. */
static bool prime_from_pattern(const PatternSet *off, const int *anchor, int width,
                               const PricedLiteral *rank, int *cube, int *order, uint64_t *suffix,
                               uint64_t *prefix) {
    memcpy(cube, anchor, (size_t)width * sizeof(int));
    int n = 0;
    if (rank) {
        for (size_t j = 0; j < (size_t)2 * width; ++j) {
            int i = rank[j].input;
            if (cube[i] == rank[j].value) {
                order[n++] = i;
            }
        }
    } else {
        for (int i = 0; i < width; ++i) {
            if (cube[i]) {
                order[n++] = i;
            }
        }
    }
    int words = off->words;
    for (int w = 0; w < words; ++w) {
        suffix[(size_t)n * words + w] = prefix[w] = row_mask(off, w);
    }
    for (int k = n - 1; k >= 0; --k) {
        const uint64_t *mask = literal(off, order[k], cube[order[k]]);
        uint64_t *current = suffix + (size_t)k * words;
        for (int w = 0; w < words; ++w) {
            current[w] = current[words + w] & mask[w];
        }
    }
    for (int w = 0; w < words; ++w) {
        if (suffix[w]) {
            return false;
        }
    }
    for (int k = 0; k < n; ++k) {
        const uint64_t *rest = suffix + (size_t)(k + 1) * words;
        int w = 0;
        while (w < words && !(prefix[w] & rest[w])) {
            ++w;
        }
        int i = order[k];
        if (w == words) {
            cube[i] = 0;
        } else {
            const uint64_t *mask = literal(off, i, cube[i]);
            for (w = 0; w < words; ++w) {
                prefix[w] &= mask[w];
            }
        }
    }
    return true;
}

static PIChartView chart_view(const ProgressiveNativeMaster *m) {
    return (PIChartView){
        .bits = m->coverage, .words = m->words, .cov_bits = 64, .rows = m->rows, .cols = m->count};
}

static double now_seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static ProgressiveCoverStatus load_pool(const ProgressivePoolDomain *domain, const char *path,
                                        const PatternSet *on, const PatternSet *off,
                                        ProgressiveNativeMaster *m, uint64_t *bits,
                                        uint64_t *off_bits, int *incumbent, int *cardinality) {
    ProgressiveColumnPool pool = {0};
    ProgressiveColumnPoolStatus read =
        progressive_column_pool_load_domain(path, domain, on->words, &pool);
    if (read != PROGRESSIVE_COLUMN_POOL_OK) {
        fprintf(stderr, "IPC symbolic pool: %s\n", progressive_column_pool_status_name(read));
        return PROGRESSIVE_COVER_PERSISTENCE_ERROR;
    }
    ProgressiveCoverStatus status = PROGRESSIVE_COVER_INVALID_INPUT;
    if (pool.incumbent_cardinality > on->rows) {
        goto done;
    }
    for (int c = 0; c < pool.count; ++c) {
        const int *p = pool.patterns + (size_t)c * m->ninputs;
        if (matching_rows(off, p, m->ninputs, off_bits) ||
            !matching_rows(on, p, m->ninputs, bits) ||
            memcmp(bits, pool.coverage + (size_t)c * on->words,
                   (size_t)on->words * sizeof(*bits))) {
            goto done;
        }
        bool added;
        if (progressive_native_master_insert(m, bits, p, &added) != PROGRESSIVE_NATIVE_MASTER_OK) {
            status = PROGRESSIVE_COVER_OUT_OF_MEMORY;
            goto done;
        }
    }
    PIChartView chart = chart_view(m);
    if (!progressive_native_master_map_solution(m, NULL, pool.incumbent_cardinality,
                                                pool.incumbent_solution, incumbent) ||
        !cover_is_feasible(&chart, incumbent, pool.incumbent_cardinality)) {
        goto done;
    }
    *cardinality = pool.incumbent_cardinality;
    status = PROGRESSIVE_COVER_OK;
done:
    progressive_column_pool_destroy(&pool);
    return status;
}

static ProgressiveCoverStatus solve_chart(ProgressiveNativeMaster *m,
                                          const ProgressiveCoverOptions *options, int *warm,
                                          int warm_count, double *prices, int **selected,
                                          int *count) {
    *selected = malloc((size_t)m->count * sizeof(int));
    if (!*selected) {
        return PROGRESSIVE_COVER_OUT_OF_MEMORY;
    }
    PIChartView chart = chart_view(m);
    if (m->count == 1) {
        (*selected)[0] = 0;
        *count = 1;
    } else if (options->master_backend == PROGRESSIVE_MASTER_GUROBI) {
        if (!gurobi_multiobjective(&chart, NULL, warm, warm_count, *selected, count)) {
            return PROGRESSIVE_COVER_SOLVER_ERROR;
        }
    } else {
        ProgressiveNativeMasterStatus rc = progressive_native_master_solve(
            m, options->native_effort_level, warm, warm_count, *selected, count, prices, NULL);
        if (rc != PROGRESSIVE_NATIVE_MASTER_OK) {
            return PROGRESSIVE_COVER_SOLVER_ERROR;
        }
    }
    if (!cover_is_feasible(&chart, *selected, *count)) {
        return PROGRESSIVE_COVER_SOLVER_ERROR;
    }
    if (warm_count > 0 && *count > warm_count) {
        memcpy(*selected, warm, (size_t)warm_count * sizeof(int));
        *count = warm_count;
    }
    return PROGRESSIVE_COVER_OK;
}

/* The chart incumbent covers all ON patterns. When testing a deletion, only
 * rows with no remaining whole-pattern owner need a union coverage check.
 * A failed deletion has a private ON witness which survives later deletions. */
static int finish_cover(const PIstorage *rows, const ProgressiveNativeMaster *master,
                        const int *solution, int *selected, int count, uint64_t *covered,
                        int *overlap, int *point, int *stack) {
    int remaining = count;
    for (int c = 0; c < count && remaining > 1; ++c) {
        int candidate = selected[c];
        const int *term = master->patterns + (size_t)candidate * rows->inputs;
        selected[c] = -1;
        memset(covered, 0, (size_t)master->words * sizeof(*covered));
        for (int t = 0; t < count; ++t) {
            if (selected[t] < 0) continue;
            const uint64_t *column = master->coverage + (size_t)selected[t] * master->words;
            for (int w = 0; w < master->words; ++w) covered[w] |= column[w];
        }
        bool redundant = true;
        for (int r = 0; r < rows->ON_minterms; ++r) {
            if (covered[r / 64] & (UINT64_C(1) << (r % 64))) continue;
            const int *row = rows->ON_set + (size_t)r * rows->inputs;
            /* Outside the deleted term, coverage cannot have changed. */
            int i = 0;
            for (; i < rows->inputs; ++i) {
                if (row[i] && term[i] && row[i] != term[i]) break;
                overlap[i] = row[i] ? row[i] : term[i];
            }
            if (i == rows->inputs &&
                uncovered_point(overlap, rows->inputs, solution, count, selected, point, stack,
                                NULL) != PATTERNS_VALID) {
                redundant = false;
                break;
            }
        }
        if (redundant) --remaining;
        else selected[c] = candidate;
    }
    return remaining;
}

ProgressiveCoverStatus progressive_pattern_cover(const PIstorage *rows,
                                                 const ProgressiveCoverOptions *options,
                                                 ProgressiveCoverResult *result) {
    if (!rows || !options || !result || rows->inputs <= 0 || rows->ON_minterms <= 0 ||
        rows->OFF_minterms <= 0 || !rows->ON_set || !rows->OFF_set ||
        rows->pichart_words != 1 + (rows->ON_minterms - 1) / 64 ||
        options->native_effort_level < 0 || options->native_effort_level > 2 ||
        options->column_pool_snapshot_count < 0 ||
        (options->column_pool_snapshot_count && !options->column_pool_snapshots)) {
        return PROGRESSIVE_COVER_INVALID_INPUT;
    }
    const double start = now_seconds();
    const int width = rows->inputs;
    PatternSet on = {.rows = rows->ON_minterms, .words = rows->pichart_words};
    PatternSet off = {.rows = rows->OFF_minterms, .words = 1 + (rows->OFF_minterms - 1) / 64};
    uint64_t source_bytes = ((uint64_t)on.rows + off.rows) * width * sizeof(int);
    uint64_t fixed_bytes =
        source_bytes + (uint64_t)width * (2ULL * on.words + 3ULL * off.words) * sizeof(uint64_t) +
        2ULL * width * sizeof(PricedLiteral) + (uint64_t)on.rows * sizeof(double) +
        (3ULL * width + on.rows) * sizeof(int) +
        (2ULL * on.words + 2ULL * off.words) * sizeof(uint64_t);
    uint64_t budget = options->memory_budget_bytes;
    if (fixed_bytes > SIZE_MAX || (budget && fixed_bytes > budget)) {
        return PROGRESSIVE_COVER_RESOURCE_LIMIT;
    }
    ProgressiveNativeMaster master;
    progressive_native_master_initialize(&master, on.rows, on.words, width);
    ProgressiveCoverStatus status = PROGRESSIVE_COVER_OUT_OF_MEMORY;
    int *cube = malloc((size_t)width * sizeof(int));
    int *order = malloc((size_t)width * sizeof(int));
    int *warm = malloc((size_t)on.rows * sizeof(int));
    uint64_t *suffix = malloc(((size_t)width + 1) * off.words * sizeof(uint64_t));
    uint64_t *off_bits = malloc((size_t)off.words * sizeof(uint64_t));
    uint64_t *bits = malloc((size_t)on.words * sizeof(uint64_t));
    uint64_t *covered = calloc((size_t)on.words, sizeof(uint64_t));
    double *prices = calloc((size_t)on.rows, sizeof(double));
    PricedLiteral *rank = malloc((size_t)2 * width * sizeof(*rank));
    int *hull = malloc((size_t)width * sizeof(int));
    int *selected = NULL;
    int warm_count = 0, count = 0;
    if (!cube || !order || !warm || !suffix || !off_bits || !bits || !covered || !prices || !rank ||
        !hull || !prepare_set(&on, rows->ON_set, width, false) ||
        !prepare_set(&off, rows->OFF_set, width, true)) {
        goto done;
    }

    ProgressivePoolDomain domain = progressive_pattern_pool_domain(rows);
    if (options->column_pool_input_path) {
        status = load_pool(&domain, options->column_pool_input_path, &on, &off, &master, bits,
                           off_bits, warm, &warm_count);
        if (status != PROGRESSIVE_COVER_OK) {
            goto done;
        }
        result->column_pool_loaded_columns = master.count;
    }
    /* The smallest cube containing every ON pattern gives an exact
     * one-term test. Its prime also covers any ON rows with extra dashes. */
    memcpy(hull, rows->ON_set, (size_t)width * sizeof(int));
    for (int r = 1; r < on.rows; ++r) {
        const int *row = rows->ON_set + (size_t)r * width;
        for (int i = 0; i < width; ++i) {
            if (hull[i] != row[i]) {
                hull[i] = 0;
            }
        }
    }
    bool one_cube = prime_from_pattern(&off, hull, width, NULL, cube, order, suffix, off_bits);
    if (one_cube) {
        matching_rows(&on, cube, width, covered);
        bool added;
        if (progressive_native_master_insert(&master, covered, cube, &added) !=
            PROGRESSIVE_NATIVE_MASTER_OK) {
            status = PROGRESSIVE_COVER_OUT_OF_MEMORY;
            goto done;
        }
    }
    for (int pass = 0; pass < 2; ++pass) {
        for (int r = 0; r < on.rows; ++r) {
            if (!pass && (covered[r / 64] & (UINT64_C(1) << (r % 64)))) {
                continue;
            }
            if (pass && options->time_limit_seconds > 0 &&
                now_seconds() - start >= options->time_limit_seconds) {
                break;
            }
            const int *anchor = rows->ON_set + (size_t)r * width;
            if (!prime_from_pattern(&off, anchor, width, pass ? rank : NULL, cube, order, suffix,
                                    off_bits)) {
                fprintf(stderr, "IPC input contains overlapping ON and OFF rows.\n");
                result->conflicts++;
                status = PROGRESSIVE_COVER_INVALID_INPUT;
                goto done;
            }
            matching_rows(&on, cube, width, bits);
            for (int w = 0; w < on.words; ++w) {
                covered[w] |= bits[w];
            }
            bool added;
            if (master.count == master.capacity && budget) {
                uint64_t capacity = master.capacity ? 2ULL * master.capacity : 64;
                uint64_t column_bytes =
                    (uint64_t)width * sizeof(int) + (uint64_t)on.words * sizeof(uint64_t) + 64;
                if (capacity > (budget - fixed_bytes) / column_bytes) {
                    if (pass) {
                        break;
                    }
                    status = PROGRESSIVE_COVER_RESOURCE_LIMIT;
                    goto done;
                }
            }
            if (progressive_native_master_insert(&master, bits, cube, &added) !=
                PROGRESSIVE_NATIVE_MASTER_OK) {
                status = PROGRESSIVE_COVER_OUT_OF_MEMORY;
                goto done;
            }
        }
        result->pricing_rounds++;
        free(selected);
        selected = NULL;
        status = solve_chart(&master, options, warm_count ? warm : NULL, warm_count, prices,
                             &selected, &count);
        if (status != PROGRESSIVE_COVER_OK) {
            goto done;
        }
        if (pass || count == 1 ||
            (options->time_limit_seconds > 0 &&
             now_seconds() - start >= options->time_limit_seconds)) {
            break;
        }
        if (count > on.rows) {
            status = PROGRESSIVE_COVER_SOLVER_ERROR;
            goto done;
        }
        memcpy(warm, selected, (size_t)count * sizeof(int));
        warm_count = count;
        price_literals(&on, width, prices, rank);
    }
    result->solution = malloc((size_t)count * width * sizeof(int));
    if (!result->solution) {
        status = PROGRESSIVE_COVER_OUT_OF_MEMORY;
        goto done;
    }
    memset(covered, 0, (size_t)on.words * sizeof(*covered));
    for (int c = 0; c < count; ++c) {
        const int *p = master.patterns + (size_t)selected[c] * width;
        if (matching_rows(&off, p, width, off_bits) || !matching_rows(&on, p, width, bits)) {
            status = PROGRESSIVE_COVER_SOLVER_ERROR;
            goto done;
        }
        for (int w = 0; w < on.words; ++w) {
            covered[w] |= bits[w];
        }
        for (int i = 0; i < width; ++i) {
            result->solution[(size_t)i * count + c] = p[i];
        }
    }
    for (int w = 0; w < on.words; ++w) {
        if (covered[w] != row_mask(&on, w)) {
            status = PROGRESSIVE_COVER_SOLVER_ERROR;
            goto done;
        }
    }
    int finished = finish_cover(rows, &master, result->solution, selected, count, covered,
                                hull, cube, order);
    result->cardinality = finished;
    result->incumbent_generation = 1;
    result->incumbent_source = PROGRESSIVE_INCUMBENT_PRICED_MASTER;
    result->stop_reason = PROGRESSIVE_STOP_PATTERN_COVER;
    result->retained_columns = master.count;
    result->memory_budget_bytes = budget;
    result->lp_objective = NAN;
    result->global_bound_requested = options->global_bound_time_limit_seconds > 0;
    result->global_bound_status = PROGRESSIVE_GLOBAL_BOUND_UNSUPPORTED;
    if (result->global_bound_requested) {
        fprintf(stderr, "CCUBES_PROGRESSIVE_GLOBAL_BOUND status=unsupported scope=global "
                        "model=ternary-patterns\n");
    }
    result->elapsed_seconds = now_seconds() - start;
    /* Pool warm starts must remain feasible in the whole-pattern chart. */
    for (int k = 0; k <= options->column_pool_snapshot_count; ++k) {
        const char *path = options->column_pool_output_path;
        if (k < options->column_pool_snapshot_count) {
            if (options->column_pool_snapshots[k].elapsed_seconds > result->elapsed_seconds) {
                continue;
            }
            path = options->column_pool_snapshots[k].path;
        }
        if (path && progressive_column_pool_save_domain(
                        path, &domain, on.words, master.count, master.patterns, master.coverage,
                        count, result->solution) != PROGRESSIVE_COLUMN_POOL_OK) {
            status = PROGRESSIVE_COVER_PERSISTENCE_ERROR;
            goto done;
        }
        if (path) {
            result->column_pool_saved_columns = master.count;
        }
    }
    if (finished < count) {
        for (int i = 0; i < width; ++i) {
            int dest = 0;
            for (int c = 0; c < count; ++c) {
                if (selected[c] >= 0) {
                    result->solution[(size_t)i * finished + dest++] =
                        result->solution[(size_t)i * count + c];
                }
            }
        }
    }
    if (options->incumbent_callback &&
        !options->incumbent_callback(width, finished, result->solution, 0, 1,
                                     options->incumbent_callback_data)) {
        status = PROGRESSIVE_COVER_PERSISTENCE_ERROR;
        goto done;
    }
    result->incumbent_valid = true;
    fprintf(stderr, "CCUBES_IPC_SYMBOLIC on_patterns=%d off_patterns=%d columns=%d cover=%d chart_cover=%d\n",
            on.rows, off.rows, master.count, finished, count);
done:
    if (status != PROGRESSIVE_COVER_OK) {
        free(result->solution);
        result->solution = NULL;
    }
    free(cube);
    free(order);
    free(warm);
    free(suffix);
    free(off_bits);
    free(bits);
    free(covered);
    free(prices);
    free(rank);
    free(hull);
    free(selected);
    free(on.matches);
    free(off.matches);
    progressive_native_master_destroy(&master);
    return status;
}
