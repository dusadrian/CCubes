/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */

#include "progressive_patterns.h"
#include "pattern_coverage.h"
#include "ccubes_threads.h"
#include "cover_validation.h"
#include "lagrangian.h"
#include <limits.h>

typedef struct {
    int column, outputs, literals, tie;
} Removal;

typedef struct {
    const PIstorage *rows;
    int width, outputs, capacity, count;
    int *pool, *neighbors, *cover, *region, *point, *stack;
    unsigned char *legal, *active, *best;
    Removal *order;
    int best_rows;
    uint64_t best_literals, best_connections;
    NsatBudget budget;
} JointCover;

static bool expired(void *context) {
    return ccubes_monotonic_nanoseconds() >= *(const uint64_t *)context;
}

static bool intersects(const int *a, const int *b, int width) {
    for (int i = 0; i < width; ++i)
        if (a[i] && b[i] && a[i] != b[i]) return false;
    return true;
}

static bool contains(const int *a, const int *b, int width) {
    for (int i = 0; i < width; ++i)
        if (a[i] && a[i] != b[i]) return false;
    return true;
}

static bool hits_rows(const int *p, const int *rows, int count, int width) {
    for (int r = 0; r < count; ++r)
        if (intersects(p, rows + (size_t)r * width, width)) return true;
    return false;
}

static int add_geometry(JointCover *j, const int *p) {
    for (int c = 0; c < j->count; ++c) {
        if (!memcmp(j->pool + (size_t)c * j->width, p, (size_t)j->width * sizeof(int))) return c;
    }
    if (j->count == j->capacity) return -1;
    memcpy(j->pool + (size_t)j->count * j->width, p, (size_t)j->width * sizeof(int));
    return j->count++;
}

static bool classify(JointCover *j, int first) {
    for (int c = first; c < j->count; ++c) {
        const int *p = j->pool + (size_t)c * j->width;
        for (int o = 0; o < j->outputs; ++o) {
            const PIstorage *r = &j->rows[o];
            if (!nsat_work(&j->budget, 1ULL + r->ON_minterms + r->OFF_minterms)) return false;
            j->legal[(size_t)c * j->outputs + o] =
                !hits_rows(p, r->OFF_set, r->OFF_minterms, j->width) &&
                 hits_rows(p, r->ON_set, r->ON_minterms, j->width);
        }
    }
    return true;
}

/* A narrower geometry already served on every legal output by a broader
 * product adds no choice to the joint chart. Drop only the new candidate. */
static bool add_candidate(JointCover *j, const int *p) {
    int c = j->count;
    if (add_geometry(j, p) != c) return true;
    if (!classify(j, c)) return false;
    const unsigned char *pins = j->legal + (size_t)c * j->outputs;
    for (int k = 0; k < c; ++k) {
        if (!contains(j->pool + (size_t)k * j->width, p, j->width)) continue;
        const unsigned char *other = j->legal + (size_t)k * j->outputs;
        int o = 0;
        while (o < j->outputs && (!pins[o] || other[o])) ++o;
        if (o == j->outputs) {
            --j->count;
            break;
        }
    }
    return true;
}

/* Removing one attachment can only uncover ON assignments inside its cube.
 * Restrict the symbolic union test to its active, intersecting neighbors. */
static PatternCheck removable(JointCover *j, int c, int o) {
    const PIstorage *r = &j->rows[o];
    int width = j->width, n = 0;
    const int *p = j->pool + (size_t)c * width;
    if (!nsat_work(&j->budget, j->count)) return CHECK_STOPPED;
    for (int k = 0; k < j->count; ++k) {
        if (k == c || !j->active[(size_t)k * j->outputs + o]) continue;
        const int *q = j->pool + (size_t)k * width;
        if (contains(q, p, width)) return PATTERNS_VALID;
        if (intersects(p, q, width)) j->neighbors[n++] = k;
    }
    if (!n) return MISSED_ON; /* All legal attachments intersect ON. */
    for (int k = 0; k < n; ++k) {
        const int *q = j->pool + (size_t)j->neighbors[k] * width;
        for (int i = 0; i < width; ++i) j->cover[(size_t)i * n + k] = q[i];
    }
    PatternCheck check = uncovered_point(p, width, j->cover, n, NULL, j->point, j->stack, &j->budget);
    if (check != MISSED_ON || hits_rows(j->point, r->ON_set, r->ON_minterms, width)) return check;
    /* The first uncovered assignment is a don't-care. Check the affected care regions. */
    for (int z = 0; z < r->ON_minterms; ++z) {
        const int *on = r->ON_set + (size_t)z * width;
        if (!intersects(on, p, width)) continue;
        for (int i = 0; i < width; ++i) j->region[i] = on[i] ? on[i] : p[i];
        check = uncovered_point(j->region, width, j->cover, n, NULL, j->point, j->stack, &j->budget);
        if (check != PATTERNS_VALID) return check;
    }
    return PATTERNS_VALID;
}

static int removal_order(const void *lhs, const void *rhs) {
    const Removal *a = lhs, *b = rhs;
    if (a->outputs != b->outputs) return a->outputs - b->outputs;
    if (a->literals != b->literals) return b->literals - a->literals;
    return a->tie - b->tie;
}

static void select_products(JointCover *j, const int *selection, int count, bool reverse) {
    if (selection) {
        memset(j->active, 0, (size_t)j->count * j->outputs);
        for (int t = 0; t < count; ++t) {
            size_t offset = (size_t)selection[t] * j->outputs;
            memcpy(j->active + offset, j->legal + offset, (size_t)j->outputs);
        }
    } else {
        memcpy(j->active, j->legal, (size_t)j->count * j->outputs);
    }
    for (int c = 0; c < j->count; ++c) {
        Removal item = {.column = c, .tie = reverse ? -c : c};
        for (int i = 0; i < j->width; ++i) item.literals += j->pool[(size_t)c * j->width + i] != 0;
        for (int o = 0; o < j->outputs; ++o) item.outputs += j->active[(size_t)c * j->outputs + o];
        j->order[c] = item;
    }
    qsort(j->order, j->count, sizeof(Removal), removal_order);
    int rows = 0;
    uint64_t literals = 0, connections = 0;
    for (int t = 0; t < j->count; ++t) {
        int c = j->order[t].column;
        unsigned char *attached = j->active + (size_t)c * j->outputs;
        int o = 0;
        for (; o < j->outputs; ++o) {
            if (!attached[o]) continue;
            PatternCheck test = removable(j, c, o);
            if (test == CHECK_STOPPED) return;
            if (test == MISSED_ON) break;
        }
        if (o == j->outputs) memset(attached, 0, (size_t)j->outputs);
        else {
            ++rows;
            literals += j->order[t].literals;
        }
    }
    if (rows > j->best_rows || (rows == j->best_rows && literals > j->best_literals)) return;
    /* Each surviving product has a private witness on at least one output.
     * Trim its other connections while keeping that shared product available. */
    for (int t = 0; t < j->count; ++t) {
        int c = j->order[t].column;
        for (int o = 0; o < j->outputs; ++o) {
            unsigned char *attached = &j->active[(size_t)c * j->outputs + o];
            if (!*attached) continue;
            PatternCheck test = removable(j, c, o);
            if (test == CHECK_STOPPED) return;
            if (test == PATTERNS_VALID) *attached = 0;
            else ++connections;
        }
    }
    if (rows == j->best_rows && literals == j->best_literals && connections >= j->best_connections) return;
    memcpy(j->best, j->active, (size_t)j->count * j->outputs);
    j->best_rows = rows;
    j->best_literals = literals;
    j->best_connections = connections;
}

/* An intersection of scalar products is legal for both outputs. Drop
 * literals against both OFF sets to discover broader shareable products. */
static void generate_shared_primes(JointCover *j) {
    int width = j->width;
    for (int a = 0; a < j->outputs; ++a) {
        const PIstorage *left = j->rows + a;
        for (int b = a + 1; b < j->outputs; ++b) {
            const PIstorage *right = j->rows + b;
            for (int l = 0; l < left->solmin; ++l) {
                for (int r = 0; r < right->solmin; ++r) {
                    if (j->count == j->capacity || !nsat_work(&j->budget, width)) return;
                    int i = 0;
                    for (; i < width; ++i) {
                        int x = left->solution[(size_t)i * left->solmin + l];
                        int y = right->solution[(size_t)i * right->solmin + r];
                        if (x && y && x != y) break;
                        j->region[i] = x ? x : y;
                    }
                    if (i < width) continue;
                    int c = 0;
                    for (; c < j->count; ++c) {
                        const unsigned char *legal = j->legal + (size_t)c * j->outputs;
                        if (legal[a] && legal[b] &&
                            contains(j->pool + (size_t)c * width, j->region, width)) break;
                    }
                    if (!nsat_work(&j->budget, c + 1)) return;
                    if (c < j->count) continue;
                    for (i = 0; i < width; ++i) {
                        int value = j->region[i];
                        if (!value) continue;
                        j->region[i] = 0;
                        if (hits_rows(j->region, left->OFF_set, left->OFF_minterms, width) ||
                            hits_rows(j->region, right->OFF_set, right->OFF_minterms, width))
                            j->region[i] = value;
                    }
                    if (!add_candidate(j, j->region)) return;
                }
            }
        }
    }
}

/* A single column buys one product across all its eligible output pins.
 * Only a missed (output, ON assignment) enters the relaxation. */
static void reselect(JointCover *j, int effort, uint64_t deadline) {
    if (!nsat_poll(&j->budget) || j->best_rows > (INT_MAX - 64) / 8) return;
    int limit = 8 * j->best_rows + 64, words = 1 + (limit - 1) / 64;
    size_t cells;
    if (!nsat_mul(j->count, words, &cells)) return;
    uint64_t *bits = nsat_alloc(&j->budget, cells, sizeof(uint64_t));
    int *warm = nsat_alloc(&j->budget, j->count, sizeof(int));
    int *trial = nsat_alloc(&j->budget, j->count, sizeof(int));
    if (!bits || !warm || !trial) goto done;
    memset(bits, 0, cells * sizeof(*bits));
    int warm_count = 0, count = 0;
    for (int c = 0; c < j->count; ++c)
        if (memchr(j->best + (size_t)c * j->outputs, 1, (size_t)j->outputs)) warm[warm_count++] = c;

    PIChartView chart = {.bits = bits, .words = words, .cov_bits = 64, .cols = j->count};
    uint64_t incidences = 0;
    while (nsat_poll(&j->budget)) {
        int previous = chart.rows;
        for (int o = 0; o < j->outputs; ++o) {
            int n = 0;
            for (int t = 0; t < count; ++t)
                if (j->legal[(size_t)trial[t] * j->outputs + o]) j->neighbors[n++] = trial[t];
            for (int k = 0; k < n; ++k)
                for (int i = 0; i < j->width; ++i)
                    j->cover[(size_t)i * n + k] = j->pool[(size_t)j->neighbors[k] * j->width + i];
            for (int r = 0; r < j->rows[o].ON_minterms; ++r) {
                const int *on = j->rows[o].ON_set + (size_t)r * j->width;
                PatternCheck check = uncovered_point(on, j->width, j->cover, n, NULL,
                                                     j->point, j->stack, &j->budget);
                if (check == CHECK_STOPPED) goto done;
                if (check == PATTERNS_VALID) continue;
                if (chart.rows == limit || !nsat_work(&j->budget, j->count)) goto done;
                int w = chart.rows / 64;
                uint64_t bit = UINT64_C(1) << (chart.rows++ % 64);
                for (int c = 0; c < j->count; ++c) {
                    if (j->legal[(size_t)c * j->outputs + o] &&
                        contains(j->pool + (size_t)c * j->width, j->point, j->width)) {
                        bits[(size_t)c * words + w] |= bit;
                        ++incidences;
                    }
                }
            }
        }
        if (previous == chart.rows) {
            select_products(j, trial, count, false);
            break;
        }
        uint64_t solver_bytes = 2 * sizeof(int) * incidences + 128ULL * (chart.rows + (uint64_t)j->count);
        if (solver_bytes > nsat_memory_available(&j->budget) || !nsat_poll(&j->budget)) break;
        solve_scp_lagrangian_until(&chart, NULL, trial, &count, effort,
                                   warm, warm_count, false, deadline);
        if (count <= 0 || count > warm_count || !cover_is_feasible(&chart, trial, count)) break;
    }
done:
    nsat_free(&j->budget, bits, cells * sizeof(*bits));
    nsat_free(&j->budget, warm, (size_t)j->count * sizeof(*warm));
    nsat_free(&j->budget, trial, (size_t)j->count * sizeof(*trial));
}

/* Replace every output atomically from the caller's perspective. An interrupted
 * later search can still publish an earlier, fully checked improvement. */
static bool install_cover(const JointCover *j, PIstorage *out) {
    size_t values, solution_bytes;
    size_t indices;
    size_t available = nsat_memory_available(&j->budget);
    if (j->best_connections > SIZE_MAX ||
        !nsat_mul(j->outputs, sizeof(int *) + sizeof(int), &indices) ||
        !nsat_mul((size_t)j->best_connections, j->width, &values) ||
        !nsat_mul(values, sizeof(int), &solution_bytes) ||
        available < indices || solution_bytes > available - indices) return false;
    int **solutions = calloc((size_t)j->outputs, sizeof(*solutions));
    int *counts = calloc((size_t)j->outputs, sizeof(*counts));
    bool ok = solutions && counts;
    for (int o = 0; ok && o < j->outputs; ++o) {
        for (int c = 0; c < j->count; ++c) counts[o] += j->best[(size_t)c * j->outputs + o];
        if (!counts[o]) continue;
        solutions[o] = malloc((size_t)counts[o] * j->width * sizeof(int));
        if (!solutions[o]) {
            ok = false;
            break;
        }
        int t = 0;
        for (int c = 0; c < j->count; ++c) {
            if (!j->best[(size_t)c * j->outputs + o]) continue;
            for (int i = 0; i < j->width; ++i)
                solutions[o][(size_t)i * counts[o] + t] = j->pool[(size_t)c * j->width + i];
            ++t;
        }
    }
    for (int o = 0; solutions && o < j->outputs; ++o) {
        if (ok) {
            free(out[o].solution);
            out[o].solution = solutions[o];
            out[o].solmin = counts[o];
        } else free(solutions[o]);
    }
    free(counts);
    free(solutions);
    return ok;
}

void progressive_pattern_joint_finish(PIstorage *out, int width, int outputs,
                                      const ProgressiveCoverOptions *options) {
    if (outputs < 2 || width <= 0) return;
    uint64_t links = 0;
    for (int o = 0; o < outputs; ++o) links += out[o].solmin;
    if (!links || links > INT_MAX / 6) return;
    uint64_t capacity = 6 * links;
    if (options->memory_budget_bytes) {
        uint64_t fixed = 3ULL * width * sizeof(int);
        uint64_t per_cube = 2ULL * width * sizeof(int) + 3ULL * outputs + sizeof(int) + sizeof(Removal);
        if (options->memory_budget_bytes <= fixed) return;
        uint64_t affordable = (options->memory_budget_bytes - fixed) / per_cube;
        if (affordable < links) return;
        if (capacity > affordable) capacity = affordable;
    }
    double seconds = options->time_limit_seconds;
    if (seconds <= 0 || seconds > 10) seconds = 10;
    uint64_t deadline = ccubes_monotonic_nanoseconds() + (uint64_t)(seconds * 1e9);
    JointCover j = {.rows = out, .width = width, .outputs = outputs, .capacity = (int)capacity};
    j.budget.limits = (NsatLimits){.work = UINT64_C(1500000000), .memory_bytes = options->memory_budget_bytes,
                                   .poll = expired, .context = &deadline};
    bool publish_best = false;
    int initial = 0;
    uint64_t initial_literals = 0;
    size_t cells, coords;
    if (!nsat_mul(j.capacity, outputs, &cells) || !nsat_mul(j.capacity, width, &coords)) return;
    j.pool = nsat_alloc(&j.budget, coords, sizeof(int));
    j.cover = nsat_alloc(&j.budget, coords, sizeof(int));
    j.neighbors = nsat_alloc(&j.budget, j.capacity, sizeof(int));
    j.region = nsat_alloc(&j.budget, width, sizeof(int));
    j.point = nsat_alloc(&j.budget, width, sizeof(int));
    j.stack = nsat_alloc(&j.budget, width, sizeof(int));
    j.order = nsat_alloc(&j.budget, j.capacity, sizeof(Removal));
    j.legal = nsat_alloc(&j.budget, cells, 1);
    j.active = nsat_alloc(&j.budget, cells, 1);
    j.best = nsat_alloc(&j.budget, cells, 1);
    if (!j.pool || !j.cover || !j.neighbors || !j.region || !j.point || !j.stack ||
        !j.order || !j.legal || !j.active || !j.best) goto done;
    memset(j.best, 0, cells);
    for (int o = 0; o < outputs; ++o) {
        for (int t = 0; t < out[o].solmin; ++t) {
            if (!nsat_work(&j.budget, 1ULL + j.count)) goto done;
            for (int i = 0; i < width; ++i)
                j.point[i] = out[o].solution[(size_t)i * out[o].solmin + t];
            int c = add_geometry(&j, j.point);
            j.best[(size_t)c * outputs + o] = 1;
        }
    }
    initial = j.count;
    j.best_rows = initial;
    for (int c = 0; c < initial; ++c)
        for (int i = 0; i < width; ++i) j.best_literals += j.pool[(size_t)c * width + i] != 0;
    initial_literals = j.best_literals;
    j.best_connections = links;
    if (!classify(&j, 0)) goto done;
    select_products(&j, NULL, 0, false);
    select_products(&j, NULL, 0, true);
    /* Include original ON geometries. A more specific cube can legally drive
     * several outputs even when its scalar prime can drive only one. */
    for (int o = 0; o < outputs && j.count < j.capacity; ++o) {
        for (int r = 0; r < out[o].ON_minterms && j.count < j.capacity; ++r) {
            if (!nsat_work(&j.budget, j.count)) goto publish;
            if (!add_candidate(&j, out[o].ON_set + (size_t)r * width)) goto publish;
        }
    }
    if (j.count > initial) {
        select_products(&j, NULL, 0, false);
        select_products(&j, NULL, 0, true);
    }
    int before_shared = j.count;
    if (nsat_poll(&j.budget)) generate_shared_primes(&j);
    if (j.count > before_shared && nsat_poll(&j.budget)) {
        select_products(&j, NULL, 0, false);
        select_products(&j, NULL, 0, true);
    }
    reselect(&j, options->native_effort_level, deadline);
publish:
    publish_best = true;
done:
    /* Only the geometry and winning attachments are needed to serialize.
     * Release search buffers first so staging the replacement fits tight caps. */
    nsat_free(&j.budget, j.cover, coords * sizeof(int));
    nsat_free(&j.budget, j.neighbors, (size_t)j.capacity * sizeof(int));
    nsat_free(&j.budget, j.region, (size_t)width * sizeof(int));
    nsat_free(&j.budget, j.point, (size_t)width * sizeof(int));
    nsat_free(&j.budget, j.stack, (size_t)width * sizeof(int));
    nsat_free(&j.budget, j.order, (size_t)j.capacity * sizeof(Removal));
    nsat_free(&j.budget, j.legal, cells);
    nsat_free(&j.budget, j.active, cells);
    if (publish_best) {
        bool changed = j.best_rows < initial || j.best_literals < initial_literals ||
                       j.best_connections < links;
        bool installed = changed && install_cover(&j, out);
        fprintf(stderr, "CCUBES_IPC_JOINT scalar_products=%d products=%d connections=%llu pool=%d "
                        "incumbent=%s\n", initial, installed ? j.best_rows : initial,
                (unsigned long long)(installed ? j.best_connections : links), j.count,
                installed ? "joint" : "scalar");
    }
    free(j.pool);
    free(j.best);
}
