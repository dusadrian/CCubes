/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */

#include "progressive_patterns.h"
#include "joint_redistribute.h"
#include "progressive_literal_polish.h"
#include "progressive_validation.h"
#include "literal_cover.h"
#include "pattern_coverage.h"
#include "ccubes_threads.h"
#include "cover_validation.h"
#include "lagrangian.h"
#include <limits.h>
#include <sys/stat.h>

typedef struct {
    int column, outputs, literals, tie;
} Removal;

typedef struct {
    const PIstorage *rows;
    int width, outputs, capacity, count;
    int *pool, *neighbors, *cover, *region, *point, *stack;
    unsigned char *legal, *active, *best;
    Removal *order;
    bool preserve_counts;
    bool strictly_cheaper;
    bool prune_retained;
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
static bool add_candidate(JointCover *j, const int *p, int point_id) {
    int c = j->count;
    if (add_geometry(j, p) != c) return true;
    if (point_id >= 0) {
        /* An exact point can serve only outputs listing that ON row.
         * Ordinary projection already checked disjointness and assigned
         * identical rows the same ID across all outputs. */
        for (int o = 0; o < j->outputs; ++o) {
            const PIstorage *r = j->rows + o;
            if (!nsat_work(&j->budget, 1ULL + r->ON_minterms)) return false;
            int k = 0;
            while (k < r->ON_minterms && r->ON_projection_ids[k] != point_id) ++k;
            j->legal[(size_t)c * j->outputs + o] = k < r->ON_minterms;
        }
    } else if (!classify(j, c)) return false;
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
            /* Later deletions cannot cover a retained product's ON witness.
             * Keep equal costs alive for the connection tie-break. */
            if (j->prune_retained &&
                (rows > j->best_rows ||
                 (rows == j->best_rows && literals > j->best_literals))) return;
        }
    }
    if (rows > j->best_rows || (rows == j->best_rows && literals > j->best_literals)) return;
    if (j->strictly_cheaper && rows == j->best_rows && literals == j->best_literals) return;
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
    /* A joint improvement may deliberately increase an output's term count.
     * Filter before ranking so a disallowed move cannot displace a valid one. */
    if (j->preserve_counts) {
        for (int o = 0; o < j->outputs; ++o) {
            int terms = 0;
            for (int c = 0; c < j->count; ++c)
                terms += j->active[(size_t)c * j->outputs + o];
            if (terms != j->rows[o].solmin) return;
        }
    }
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
                    if (!add_candidate(j, j->region, -1)) return;
                }
            }
        }
    }
}

/* Add a witness for each ON region that the current proposal fails to cover.
 * The same check validates point PLAs and symbolic ON regions. */
static bool add_joint_witnesses(JointCover *j, PIChartView *chart, uint64_t *bits,
                                int limit, const int *trial, int count, uint64_t *incidences) {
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
            if (check == CHECK_STOPPED) return false;
            if (check == PATTERNS_VALID) continue;
            if (chart->rows == limit || !nsat_work(&j->budget, j->count)) return false;
            int w = chart->rows / 64;
            uint64_t bit = UINT64_C(1) << (chart->rows++ % 64);
            for (int c = 0; c < j->count; ++c) {
                if (j->legal[(size_t)c * j->outputs + o] &&
                    contains(j->pool + (size_t)c * j->width, j->point, j->width)) {
                    bits[(size_t)c * chart->words + w] |= bit;
                    ++*incidences;
                }
            }
        }
    }
    return true;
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
        if (!add_joint_witnesses(j, &chart, bits, limit, trial, count, &incidences)) break;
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
            /* Intersections and new connections can lie outside the PI chart.
             * A global scalar proof is tracked separately by the caller. */
            if (out[o].solmin != counts[o] ||
                (counts[o] && memcmp(out[o].solution, solutions[o],
                                     (size_t)counts[o] * j->width * sizeof(int))))
                out[o].pi_chart_optimal = false;
            free(out[o].solution);
            out[o].solution = solutions[o];
            out[o].solmin = counts[o];
        } else free(solutions[o]);
    }
    free(counts);
    free(solutions);
    return ok;
}

typedef struct {
    int initial, products, pool;
    uint64_t initial_literals, literals, connections;
    bool installed;
} JointResult;

/* Sort references to the input-major solutions. A product and its literals
 * are charged once even if several scalar rewrites converge on it. */
typedef struct {
    const int *first;
    int stride, width, output;
} ProductRef;

typedef struct {
    int *solution;
    int saved;
} PolishTrial;

typedef struct {
    int products;
    uint64_t literals;
} ProductCost;

static int compare_products(const void *a, const void *b) {
    const ProductRef *x = a, *y = b;
    for (int i = 0; i < x->width; ++i) {
        int diff = x->first[(size_t)i * x->stride] - y->first[(size_t)i * y->stride];
        if (diff) return diff;
    }
    return 0;
}

static ProductCost merged_cost(const PIstorage *out, const PolishTrial *trial,
                               int width, int outputs, ProductRef *refs) {
    int n = 0;
    for (int o = 0; o < outputs; ++o) {
        const int *solution = trial && trial[o].solution ? trial[o].solution : out[o].solution;
        for (int t = 0; t < out[o].solmin; ++t)
            refs[n++] = (ProductRef){solution + t, out[o].solmin, width, o};
    }
    qsort(refs, n, sizeof(*refs), compare_products);
    ProductCost cost = {0};
    for (int t = 0; t < n; ++t) {
        if (t && !compare_products(&refs[t - 1], &refs[t])) continue;
        ++cost.products;
        for (int i = 0; i < width; ++i)
            cost.literals += refs[t].first[(size_t)i * refs[t].stride] != 0;
    }
    return cost;
}

/* The joint chart can select an entire ON minterm to serve several outputs.
 * Relax it once for all of its connections. Dropping literals preserves ON
 * coverage, and a drop is legal only if every connected OFF set stays disjoint.
 * Keep the original groups intact until their last reference has been found. */
static void polish_joint_minterms(PIstorage *out, int width, int outputs,
                                 uint64_t memory, JointResult *joint) {
    if (outputs < 2 || width <= 0) return;
    uint64_t links = 0;
    for (int o = 0; o < outputs; ++o) links += out[o].solmin;
    if (!links || links > INT_MAX) return;
    uint64_t bytes = links * sizeof(ProductRef) + (uint64_t)width * sizeof(int);
    if (bytes > SIZE_MAX || (memory && bytes > memory)) return;

    uint64_t start = ccubes_monotonic_nanoseconds();
    ProductRef *refs = malloc((size_t)links * sizeof(*refs));
    int *cube = malloc((size_t)width * sizeof(*cube));
    if (!refs || !cube) {
        free(refs);
        free(cube);
        return;
    }
    ProductCost before = merged_cost(out, NULL, width, outputs, refs);
    uint64_t remaining = UINT64_C(64000000); /* worst-case OFF literal probes */
    int changed = 0, skipped = 0;
    for (int first = 0, end; first < (int)links; first = end) {
        end = first + 1;
        while (end < (int)links && !compare_products(refs + first, refs + end)) ++end;
        const ProductRef *p = refs + first;
        int n = 0;
        for (; n < width; ++n) {
            cube[n] = p->first[(size_t)n * p->stride];
            if (!cube[n]) break;
        }
        if (n < width) continue;
        uint64_t rows = 0;
        for (int t = first; t < end; ++t) rows += out[refs[t].output].OFF_minterms;
        if (rows > remaining / width / width) {
            ++skipped;
            continue;
        }
        remaining -= rows * width * width;
        bool shorter = false;
        for (int i = 0; i < width; ++i) {
            int old = cube[i];
            cube[i] = 0;
            for (int t = first; t < end; ++t) {
                const PIstorage *pi = out + refs[t].output;
                if (hits_rows(cube, pi->OFF_set, pi->OFF_minterms, width)) {
                    cube[i] = old;
                    break;
                }
            }
            if (!cube[i]) shorter = true;
        }
        if (!shorter) continue;
        for (int t = first; t < end; ++t) {
            PIstorage *pi = out + refs[t].output;
            size_t term = refs[t].first - pi->solution;
            for (int i = 0; i < width; ++i)
                pi->solution[(size_t)i * pi->solmin + term] = cube[i];
            pi->pi_chart_optimal = false;
        }
        ++changed;
    }
    ProductCost after = changed ? merged_cost(out, NULL, width, outputs, refs) : before;
    if (changed) {
        joint->products = after.products;
        joint->literals = after.literals;
    }
    fprintf(stderr, "CCUBES_IPC_MINTERM_POLISH changed=%d skipped=%d products=%d->%d "
                    "literals=%llu->%llu seconds=%.6f\n", changed, skipped,
            before.products, after.products, (unsigned long long)before.literals,
            (unsigned long long)after.literals, (ccubes_monotonic_nanoseconds() - start) / 1e9);
    free(cube);
    free(refs);
}

static bool cheaper(ProductCost a, ProductCost b) {
    return a.products < b.products || (a.products == b.products && a.literals < b.literals);
}

/* When the full proposal would split shared products, retry with just the
 * outputs that leave all their shared products intact. Keep or discard an
 * entire output because its individual replacements may depend on each other. */
static bool choose_polished_cover(const PIstorage *out, PolishTrial *trial, int width,
                                  int outputs, ProductRef *refs, int links, JointResult *joint) {
    ProductCost before = {joint->products, joint->literals};
    if (!before.products) before = merged_cost(out, NULL, width, outputs, refs);
    ProductCost after = merged_cost(out, trial, width, outputs, refs);
    if (!cheaper(after, before)) {
        merged_cost(out, NULL, width, outputs, refs);
        for (int t = 0; t < links; ++t) {
            const ProductRef *p = refs + t;
            int o = p->output;
            if (!trial[o].solution) continue;
            if ((!t || compare_products(p, p - 1)) &&
                (t + 1 == links || compare_products(p, p + 1))) continue;
            ProductRef replacement = *p;
            replacement.first = trial[o].solution + (p->first - out[o].solution);
            if (compare_products(p, &replacement)) {
                free(trial[o].solution);
                trial[o].solution = NULL;
            }
        }
        after = merged_cost(out, trial, width, outputs, refs);
        if (!cheaper(after, before)) return false;
    }
    joint->products = after.products;
    joint->literals = after.literals;
    return true;
}

static int install_polish_trials(PIstorage *out, int width, int outputs, JointResult *joint,
                                 PolishTrial *trial, uint64_t links, size_t available, uint64_t *saved) {
    bool accepted = false;
    if (links && links <= INT_MAX && links <= available / sizeof(ProductRef)) {
        ProductRef *refs = malloc((size_t)links * sizeof(*refs));
        if (refs) {
            accepted = choose_polished_cover(out, trial, width, outputs, refs, (int)links, joint);
            free(refs);
        }
    }
    int changed = 0;
    for (int o = 0; o < outputs; ++o) {
        if (!trial[o].solution) continue;
        if (accepted) {
            free(out[o].solution);
            out[o].solution = trial[o].solution;
            out[o].pi_chart_optimal = false;
            if (saved) *saved += trial[o].saved;
            ++changed;
        } else free(trial[o].solution);
    }
    free(trial);
    return changed;
}

/* Keep the original scalar results through joint and pair finishing. A cheaper
 * scalar cover can destroy sharing or lose to a pair replacement. Compare
 * against the finished incumbent, including all shared product costs. */
static void select_literal_candidates(PIstorage *out, int width, int outputs, JointResult *joint,
                                      ProgressiveCoverResult *results, uint64_t memory, bool expanded) {
    uint64_t links = 0;
    bool any = false;
    for (int o = 0; o < outputs; ++o) {
        links += out[o].solmin;
        const int *candidate = expanded ? results[o].short_literal_candidate : results[o].literal_candidate;
        any |= candidate && results[o].cardinality == out[o].solmin;
    }
    if (!any || links > INT_MAX) return;
    if (memory > PROGRESSIVE_LITERAL_COVER_BYTES) memory = PROGRESSIVE_LITERAL_COVER_BYTES;
    const uint64_t bytes = (uint64_t)outputs * sizeof(PolishTrial);
    if (bytes + links * sizeof(ProductRef) > memory) return;
    PolishTrial *trial = calloc((size_t)outputs, sizeof(*trial));
    if (!trial) return;
    for (int o = 0; o < outputs; ++o) {
        ProgressiveCoverResult *r = &results[o];
        int **candidate = expanded ? &r->short_literal_candidate : &r->literal_candidate;
        if (!*candidate || r->cardinality != out[o].solmin) continue;
        trial[o].solution = *candidate;
        *candidate = NULL;
    }

    int changed = install_polish_trials(out, width, outputs, joint, trial, links, memory - bytes, NULL);
    fprintf(stderr, "%s changed=%d\n",
            expanded ? "CCUBES_IPC_SHORT_SELECTION" : "CCUBES_IPC_LITERAL_SELECTION", changed);
}

/* The polisher validates every pass and rolls back on failure. Only multiple
 * outputs need separate staging to compare the final merged PLA. */
static void polish_binary_outputs(PIstorage *out, int width, int outputs, int threads,
                                  JointResult *joint, bool pairs, uint64_t budget) {
    const uint64_t start = ccubes_monotonic_nanoseconds();
    size_t scratch = 64u * 1024u * 1024u;
    /* Separate allowances for staging, prepared rows and worker scratch. */
    if (budget && budget / 3 < scratch) scratch = (size_t)(budget / 3);
    if (!scratch || (pairs && (size_t)outputs > scratch / sizeof(PolishTrial))) return;
    PolishTrial *trial = outputs > 1 ? calloc((size_t)outputs, sizeof(*trial)) : NULL;
    if (outputs > 1 && !trial) return;
    const size_t overhead = pairs && trial ? (size_t)outputs * sizeof(*trial) : 0;
    size_t staged = overhead;
    uint64_t examined = 0, replacements = 0;
    int limited = 0;
    uint64_t links = 0, before = 0, saved = 0, nodes = 0;
    int tried = 0, changed = 0;
    for (int o = 0; o < outputs; ++o) {
        PIstorage *pi = &out[o];
        links += pi->solmin;
        if (pi->solmin <= 0 || pi->ON_minterms <= 0 || pi->OFF_minterms <= 0) continue;
        if (pi->solmin == 1 && pi->one_cube_forced) continue;
        if (pairs) {
            if (pi->solmin < 2) continue;
            uint64_t on = pi->ON_minterms, off = pi->OFF_minterms;
            if ((on + off) * width > PROGRESSIVE_PAIR_CELL_BUDGET) continue;
            /* Packed rows, bit columns, ON prefix counts and OFF totals. */
            uint64_t packed = 8 * (on + off) * ((width + 63ULL) / 64) +
                width * (12 * ((on + 63) / 64) + 8 * ((off + 63) / 64) + 8);
            if (packed > scratch) continue;
        }
        int *solution = pi->solution;
        size_t bytes = 0;
        if (trial) {
            size_t cells;
            if (!nsat_mul(pi->solmin, width, &cells) || !nsat_mul(cells, sizeof(int), &bytes) ||
                bytes > scratch - staged) continue;
            solution = malloc(bytes);
            if (!solution) continue;
            memcpy(solution, pi->solution, bytes);
        }
        WeightedMMCSPreparedRows prepared;
        if (!bounded_mmcs_prepare_binary_rows(pi, width, &prepared)) {
            if (trial) free(solution);
            continue;
        }
        ProgressiveLiteralPolishStats stats;
        bool valid = pairs
            ? progressive_literal_pair_polish(&prepared, pi->solmin, solution,
                                              PROGRESSIVE_PAIR_WORK, scratch, &stats)
            : progressive_literal_polish(&prepared, pi->solmin, solution, threads,
                                         PROGRESSIVE_LITERAL_POLISH_NODES, scratch, &stats);
        bounded_mmcs_prepared_rows_destroy(&prepared);
        if (valid) {
            ++tried;
            before += stats.literals_before;
            nodes += stats.search_nodes;
            examined += stats.pairs_examined;
            replacements += stats.pairs_replaced;
            limited += stats.node_limit_reached;
        }
        if (!valid || stats.literals_after >= stats.literals_before) {
            if (trial) free(solution);
            continue;
        }
        int saving = stats.literals_before - stats.literals_after;
        if (trial) {
            trial[o] = (PolishTrial){solution, saving};
            staged += bytes;
        } else {
            pi->pi_chart_optimal = false;
            saved = saving;
            ++changed;
        }
    }

    if (trial)
        changed = install_polish_trials(out, width, outputs, joint, trial, links,
                                        staged > overhead ? scratch - staged : 0, &saved);
    if (tried && pairs)
        fprintf(stderr, "CCUBES_PAIR_LITERAL_POLISH outputs=%d changed=%d "
                        "scalar_literals=%llu->%llu pairs=%llu proposals=%llu "
                        "nodes=%llu limited_outputs=%d seconds=%.6f\n",
                tried, changed, (unsigned long long)before, (unsigned long long)(before - saved),
                (unsigned long long)examined, (unsigned long long)replacements,
                (unsigned long long)nodes, limited, (ccubes_monotonic_nanoseconds() - start) / 1e9);
    else if (tried)
        fprintf(stderr, "CCUBES_ORDINARY_LITERAL_POLISH outputs=%d changed=%d "
                        "scalar_literals=%llu->%llu nodes=%llu seconds=%.6f\n",
                tried, changed, (unsigned long long)before, (unsigned long long)(before - saved),
                (unsigned long long)nodes, (ccubes_monotonic_nanoseconds() - start) / 1e9);
}

typedef struct {
    int *patterns;
    int count;
    uint64_t deadline;
} JointPool;

#define JOINT_REFINE_WORK UINT64_C(2000000)

/* Use the exact product and literal costs on a bounded witness chart. Any
 * proposal from a partial chart must cover all original ON regions before
 * select_products can adopt it. Costs count each selected geometry once. */
static void refine_joint_chart(JointCover *j) {
    if (j->best_rows > LITERAL_COVER_MAX_TERMS) return;
    const int limit = 8 * j->best_rows + 64;
    const int words = 1 + (limit - 1) / 64;
    size_t cells;
    if (!nsat_mul(j->count, words, &cells)) return;
    uint64_t *bits = nsat_alloc(&j->budget, cells, sizeof(*bits));
    int *cost = nsat_alloc(&j->budget, j->count, sizeof(*cost));
    if (!bits || !cost) goto done;
    memset(bits, 0, cells * sizeof(*bits));
    if (!nsat_work(&j->budget, (uint64_t)j->count * j->width)) goto done;
    for (int c = 0; c < j->count; ++c) {
        cost[c] = 0;
        for (int t = 0; t < j->width; ++t)
            cost[c] += j->pool[(size_t)c * j->width + t] != 0;
    }

    int trial[LITERAL_COVER_MAX_TERMS], count = 0;
    uint64_t incidences = 0;
    PIChartView chart = {.bits = bits, .words = words, .cov_bits = 64, .cols = j->count};
    while (nsat_poll(&j->budget)) {
        int previous = chart.rows;
        if (!add_joint_witnesses(j, &chart, bits, limit, trial, count, &incidences)) break;
        if (previous == chart.rows) {
            if (count) select_products(j, trial, count, false);
            break;
        }
        /* Reserve work for checking and trimming a witness even if the chart
         * search uses its entire allowance. */
        uint64_t left = j->budget.limits.work - j->budget.stats.work;
        if (left <= 1) break;
        PIChartView active = chart;
        active.words = 1 + (active.rows - 1) / 64;
        /* The chart buffer keeps a stride sized to the witness limit. Pack
         * the current columns for the literal solver, which uses a tight stride. */
        uint64_t *packed = NULL;
        if (active.words != chart.words) {
            packed = nsat_alloc(&j->budget, j->count, (size_t)active.words * sizeof(*packed));
            if (!packed) break;
            for (int c = 0; c < j->count; ++c)
                memcpy(packed + (size_t)c * active.words, bits + (size_t)c * words,
                       (size_t)active.words * sizeof(*packed));
            active.bits = packed;
        }
        count = j->best_rows;
        LiteralCoverResult result = literal_cover_minimize(&active, cost, &count, j->best_literals,
                                                           trial, left / 2,
                                                           nsat_memory_available(&j->budget));
        if (packed)
            nsat_free(&j->budget, packed, (size_t)j->count * active.words * sizeof(*packed));
        if (!nsat_work(&j->budget, result.work) ||
            (count == j->best_rows && result.literals >= j->best_literals)) break;
    }
done:
    nsat_free(&j->budget, bits, cells * sizeof(*bits));
    nsat_free(&j->budget, cost, (size_t)j->count * sizeof(*cost));
}

typedef enum { JOINT_ORDINARY, JOINT_IPC_POINTS, JOINT_IPC_PATTERNS } JointSource;

static void joint_finish(PIstorage *out, int width, int outputs,
                         const ProgressiveCoverOptions *options,
                         bool preserve_counts, JointSource source, JointResult *result,
                         JointPool *pool, const ProgressiveCoverResult *candidates,
                         bool refine) {
    if (outputs < 2 || width <= 0) return;
    uint64_t links = 0;
    for (int o = 0; o < outputs; ++o) links += out[o].solmin;
    if (!links || links > INT_MAX / 6) return;
    uint64_t capacity = 6 * links;
    if (refine) {
        uint64_t offered = pool->count;
        if (candidates)
            for (int o = 0; o < outputs; ++o) offered += candidates[o].joint_candidate_count;
        if (!offered) return;
        if (capacity > links + offered) capacity = links + offered;
    }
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
    uint64_t started = ccubes_monotonic_nanoseconds();
    uint64_t deadline = refine ? pool->deadline : started + (uint64_t)(seconds * 1e9);
    if (options->wall_deadline_ns && deadline > options->wall_deadline_ns)
        deadline = options->wall_deadline_ns;
    if (started >= deadline) return;
    /* Restrict early exits to normal symbolic IPC. Changing work consumed
     * by a trial can affect later decisions under an explicit deadline. */
    bool prune = source == JOINT_IPC_PATTERNS &&
                 options->master_backend == PROGRESSIVE_MASTER_NATIVE &&
                 !options->stop_on_stalled_recovery && options->native_effort_level == 0 &&
                 options->native_exact_pricing && options->native_repair_pricing &&
                 !options->joint_progress && !options->wall_deadline_ns &&
                 options->time_limit_seconds == 0 && options->global_bound_time_limit_seconds == 0;
    JointCover j = {.rows = out, .prune_retained = prune,
                    .width = width, .outputs = outputs, .capacity = (int)capacity,
                    .preserve_counts = preserve_counts, .strictly_cheaper = refine};
    j.budget.limits = (NsatLimits){.work = refine ? JOINT_REFINE_WORK : UINT64_C(1500000000),
                                   .memory_bytes = options->memory_budget_bytes,
                                   .poll = expired, .context = &deadline};
    bool publish_best = false;
    int initial = 0, retained_scalar = 0;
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
    if (refine) {
        /* Recover the original joint chart, then try scalar geometries. Each
         * geometry's eligibility is checked against all original outputs. */
        uint64_t checks = 0;
        for (int o = 0; o < outputs; ++o)
            checks += 1ULL + out[o].ON_minterms + out[o].OFF_minterms;
        /* Bound admissions independently so classification leaves work for
         * reselection. Check the bound before appending a partial candidate. */
        const uint64_t admission_limit = JOINT_REFINE_WORK / 2;
        for (int o = -1; o < outputs && j.count < j.capacity; ++o) {
            if (o >= 0 && !candidates) break;
            int count = o < 0 ? pool->count : candidates[o].joint_candidate_count;
            const int *first = o < 0 ? pool->patterns : candidates[o].joint_candidates;
            for (int c = 0; c < count && j.count < j.capacity; ++c) {
                uint64_t scan = (uint64_t)(j.count + 1) * width;
                if (j.budget.stats.work + scan + checks > admission_limit) break;
                int before = j.count;
                if (!nsat_work(&j.budget, scan) ||
                    !add_candidate(&j, first + (size_t)c * width, -1)) goto publish;
                if (o >= 0) retained_scalar += j.count - before;
            }
        }
        refine_joint_chart(&j);
        goto publish;
    }
    select_products(&j, NULL, 0, false);
    select_products(&j, NULL, 0, true);
    /* Include original ON geometries. A more specific cube can legally drive
     * several outputs even when its scalar prime can drive only one. */
    for (int o = 0; o < outputs && j.count < j.capacity; ++o) {
        for (int r = 0; r < out[o].ON_minterms && j.count < j.capacity; ++r) {
            if (!nsat_work(&j.budget, j.count)) goto publish;
            int id = source == JOINT_ORDINARY && out[o].ON_projection_ids
                ? out[o].ON_projection_ids[r] : -1;
            if (!add_candidate(&j, out[o].ON_set + (size_t)r * width, id)) goto publish;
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
        *result = (JointResult){
            .initial = initial, .initial_literals = initial_literals, .pool = j.count,
            .installed = installed,
            .products = installed ? j.best_rows : initial,
            .literals = installed ? j.best_literals : initial_literals,
            .connections = installed ? j.best_connections : links
        };
    }
    if (refine && publish_best)
        fprintf(stderr, "CCUBES_IPC_JOINT_REFINE columns=%d scalar_added=%d "
                        "products=%d->%d literals=%llu->%llu work=%llu seconds=%.6f\n",
                j.count, retained_scalar, initial, result->products,
                (unsigned long long)initial_literals, (unsigned long long)result->literals,
                (unsigned long long)j.budget.stats.work,
                (ccubes_monotonic_nanoseconds() - started) / 1e9);
    if (pool && !refine && publish_best && nsat_poll(&j.budget) &&
        coords <= PROGRESSIVE_LITERAL_COVER_BYTES / sizeof(*j.pool) &&
        coords * sizeof(*j.pool) <= options->memory_budget_bytes / 16) {
        pool->patterns = j.pool;
        pool->count = j.count;
        pool->deadline = deadline;
    } else free(j.pool);
    free(j.best);
}

typedef struct {
    JointOutput *data;
    JointImprovement gain;
    bool improved;
    int method;
} JointTrial;

typedef struct {
    const PIstorage *out;
    const JointPoints *points;
    int outputs, round, restart_trial;
    uint64_t bytes, deadline;
    bool fast;
    JointTrial *trials;
} JointBatch;

static void run_joint_trials(uint64_t first, uint64_t end, uint64_t step,
                             int id, int team, void *context) {
    (void)id;
    (void)team;
    JointBatch *b = context;
    for (uint64_t i = first; i < end; i += step) {
        JointTrial *trial = b->trials + i;
        uint64_t now = ccubes_monotonic_nanoseconds();
        if (now >= b->deadline) break;
        for (int o = 0; o < b->outputs; ++o) {
            const PIstorage *p = b->out + o;
            trial->data[o] = (JointOutput){.solution = p->solution, .terms = p->solmin};
        }
        uint32_t seed = (uint32_t)b->round * 2654435761u + (uint32_t)i;
        /* Trial zero retains the original opening. Other opening trials
         * polish first, then explore different relaxed transfer orders. */
        if ((int)i == b->restart_trial) seed = 0;
        trial->improved = joint_strategy_trial(b->points, trial->data, b->bytes,
            b->deadline == UINT64_MAX ? -1.0 : (b->deadline - now) / 1e9,
            b->fast, seed, !b->round, trial->method, &trial->gain);
    }
}

static bool better_trial(const JointImprovement *a, const JointImprovement *b) {
    if (a->products != b->products) return a->products < b->products;
    if (a->literals != b->literals) return a->literals < b->literals;
    return a->connections < b->connections;
}

/* Reserve one slot per method when possible. Allocate the rest by
 * discounted wins per attempt, with a uniform prior and stable ties. */
static void assign_portfolio(JointTrial *t, int n, int round, int restart,
                             const double *wins, const double *runs) {
    int count[JOINT_METHODS] = {0};
    for (int i = 0; i < n; ++i) {
        int m = (i + (n < JOINT_METHODS ? round % JOINT_METHODS : 0)) % JOINT_METHODS;
        if (i >= JOINT_METHODS) {
            double best = -1;
            for (int j = 0; j < JOINT_METHODS; ++j) {
                double priority = (1 + 8*wins[j]) / ((8 + runs[j]) * (1 + count[j]));
                if (priority > best) { m = j; best = priority; }
            }
        }
        if (i == restart || (!round && !i)) m = JOINT_DELETE;
        else if (!round && i == 1) m = JOINT_RELAX;
        t[i].method = m;
        ++count[m];
    }
    fprintf(stderr, "CCUBES_JOINT_PORTFOLIO round=%d slots=", round);
    for (int m = 0; m < JOINT_METHODS; ++m) fprintf(stderr, "%s%d", m ? "," : "", count[m]);
    fputc('\n', stderr);
}

/* Merge complete parents in input-major order. A failed attempt leaves
 * both parents intact, including when scratch or elapsed time runs out. */
static bool combine_trials(JointTrial *best, const JointTrial *donor, const JointPoints *points,
                           int width, int outputs, uint64_t bytes, uint64_t end, uint32_t seed) {
    size_t overhead = sizeof(JointOutput)*(size_t)outputs;
    if (bytes <= overhead) return false;
    JointOutput *mix = calloc(outputs, sizeof(*mix));
    if (!mix) return false;
    bytes -= overhead;
    bool accepted = false;
    for (int o = 0; o < outputs; ++o) {
        const JointOutput *a = best->data+o, *b = donor->data+o;
        if (a->count > INT_MAX/width - b->count) goto done;
        int k = a->count + b->count;
        if (!k) continue;
        size_t size = (size_t)k * width * sizeof(int);
        if (size >= bytes) goto done;
        int *x = malloc(size);
        if (!x) goto done;
        bytes -= size;
        mix[o].solution = x;
        mix[o].terms = k;
        for (int j = 0; j < width; ++j) {
            if (a->count) memcpy(x+j*k, a->replacement+j*a->count, a->count*sizeof(int));
            if (b->count) memcpy(x+j*k+a->count, b->replacement+j*b->count, b->count*sizeof(int));
        }
    }
    uint64_t now = ccubes_monotonic_nanoseconds();
    JointImprovement gain;
    if (now < end && joint_strategy_trial(points, mix, bytes,
            end == UINT64_MAX ? -1.0 : (end-now)/1e9, 0, seed, 0, JOINT_MERGE, &gain)
            && better_trial(&gain, &best->gain)) {
        for (int o = 0; o < outputs; ++o) {
            free(best->data[o].replacement);
            best->data[o].replacement = mix[o].replacement;
            best->data[o].count = mix[o].count;
            mix[o].replacement = NULL;
        }
        best->gain.products = gain.products;
        best->gain.literals = gain.literals;
        best->gain.connections = gain.connections;
        accepted = true;
    }
done:
    for (int o = 0; o < outputs; ++o) {
        free((void *)mix[o].solution);
        free(mix[o].replacement);
    }
    free(mix);
    return accepted;
}

static bool checkpoint_joint(const ProgressiveCoverOptions *options, const PIstorage *out,
                             JointOutput *data, int width, int outputs, int next,
                             bool archive, uint64_t bytes) {
    if (!options || !options->joint_destination) return true;
    const char *dst = options->joint_destination;
    size_t length = strlen(dst) + 64;
    char *path = malloc(length);
    if (!path) return false;
    if (archive) snprintf(path, length, "%s.round-%06d.pla", dst, next-1);
    else snprintf(path, length, "%s.checkpoint.pla", dst);
    for (int o = 0; o < outputs; ++o) {
        data[o].solution = out[o].solution;
        data[o].terms = out[o].solmin;
    }
    struct stat src, dst_stat;
    bool collision = options->joint_source && !stat(path, &dst_stat) &&
        !stat(options->joint_source, &src) && src.st_dev == dst_stat.st_dev &&
        src.st_ino == dst_stat.st_ino;
    bool ok = !collision && joint_save_checkpoint(path, data, width, outputs, next, bytes);
    fprintf(stderr, "CCUBES_JOINT_CHECKPOINT status=%s next_round=%d path=%s\n",
            ok ? "ok" : "failed", next, path);
    free(path);
    return ok;
}

/* Only the coordinator changes out, after every worker has returned.
 * Trial order breaks ties, independent of the order in which workers finish. */
static bool redistribute(PIstorage *out, int width, int outputs, int threads,
                         const ProgressiveCoverOptions *options, JointResult *joint) {
    if (outputs < 2 || width <= 0) return true;
    bool progress = options && options->joint_progress;
    bool portfolio = progress && options->joint_portfolio;
    double wins[JOINT_METHODS] = {0}, runs[JOINT_METHODS] = {0};
    bool resume = progress && options->joint_resume;
    bool fast = options && options->stop_on_stalled_recovery;
    double seconds = fast ? 3.0 : 90.0;
    if (options && options->time_limit_seconds > 0 && options->time_limit_seconds < seconds)
        seconds = options->time_limit_seconds;
    uint64_t bytes = options ? options->memory_budget_bytes : UINT64_C(268435456);
    uint64_t start = ccubes_monotonic_nanoseconds();
    uint64_t end = options && options->wall_deadline_ns ? options->wall_deadline_ns
        : progress ? UINT64_MAX : start + (uint64_t)(seconds * 1e9);
    uint64_t overhead = sizeof(JointTrial) + sizeof(JointOutput) * (uint64_t)outputs;
    if (bytes <= overhead) return !progress;

    JointOutput *care = calloc(outputs, sizeof(*care));
    if (!care) return !progress;
    uint64_t terms = 0, live = 0;
    for (int o = 0; o < outputs; ++o) {
        care[o] = (JointOutput){.on = out[o].ON_set, .off = out[o].OFF_set,
            .positives = out[o].ON_minterms, .negatives = out[o].OFF_minterms};
        terms += out[o].solmin;
    }
    bytes -= (uint64_t)outputs * sizeof(*care);
    if (!resume && !checkpoint_joint(options, out, care, width, outputs, 0, false, bytes)) {
        free(care);
        return false;
    }
    uint64_t ready = ccubes_monotonic_nanoseconds();
    if (ready >= end || bytes <= overhead) {
        free(care);
        return !resume;
    }
    JointPoints *points = joint_points_create(care, width, outputs, bytes - overhead,
        end == UINT64_MAX ? -1.0 : (end - ready) / 1e9, &live);
    if (!points) {
        fprintf(stderr, "CCUBES_JOINT_STOP reason=point-index-unavailable\n");
        free(care);
        return !resume;
    }
    bytes -= live;
    bool ok = true;
    int first = 0;
    if (resume) {
        JointImprovement cost = {0};
        if (!joint_load_checkpoint(options->joint_resume, points, care, &first, bytes, &cost)) {
            fprintf(stderr, "Invalid or incompatible joint checkpoint %s\n", options->joint_resume);
            free(care);
            joint_points_destroy(points);
            return false;
        }
        for (int o = 0; o < outputs; ++o) {
            free(out[o].solution);
            out[o].solution = care[o].replacement;
            out[o].solmin = care[o].count;
            out[o].pi_chart_optimal = false;
        }
        terms = cost.connections;
        joint->initial = joint->products = cost.initial;
        joint->initial_literals = joint->literals = cost.initial_literals;
        joint->connections = terms;
        joint->installed = true;
        fprintf(stderr, "CCUBES_JOINT_RESUME next_round=%d products=%d\n", first, cost.initial);
        ok = checkpoint_joint(options, out, care, width, outputs, first, false, bytes);
    }
    bool timed = options && options->wall_deadline_ns;
    enum { RESTART_INTERVAL = 2 };
    int patience = progress && options->joint_stall_rounds ? options->joint_stall_rounds : 3;
    int workers = 1, stalled = 0;
    if ((progress || timed) && terms > 1) {
        workers = ccubes_effective_thread_count(threads);
        if (terms < (uint64_t)workers) workers = (int)terms;
        /* Reserve space for private incidence lists, coverage counters
         * and replacement matrices before a measured peak is available. */
        uint64_t estimate = overhead + 4 * live + terms * (2048 + sizeof(int) * width);
        while (workers > 1 && bytes / workers < estimate) --workers;
    }
    fprintf(stderr, "CCUBES_JOINT_POINTS bytes=%llu seconds=%.6f opening_trials=%d\n",
            (unsigned long long)live, (ccubes_monotonic_nanoseconds() - start) / 1e9, workers);
    bool restarted = false;
    fprintf(stderr, "CCUBES_JOINT_POLICY stop=%s patience=%d restart_interval=%d\n",
            end == UINT64_MAX ? "progress" : "bounded", patience, RESTART_INTERVAL);
    for (int round = first; ok && round < INT_MAX-1; ++round) {
        uint64_t now = ccubes_monotonic_nanoseconds();
        if (now >= end || bytes / workers <= overhead) break;
        JointTrial *trials = calloc(workers, sizeof(*trials));
        JointOutput *data = calloc((size_t)outputs * workers, sizeof(*data));
        if (!trials || !data) {
            free(trials);
            free(data);
            break;
        }
        for (int i = 0; i < workers; ++i) trials[i].data = data + (size_t)i * outputs;
        /* Preserve most of the shared deadline for rounds from each winner. */
        uint64_t stop = round || end == UINT64_MAX ? end : now + (end - now) / (timed ? 6 : 3);
        /* Reapply the initial polish and deletion strategy to the current
         * winner. Keep the other trials exploring relaxed transfers. Once
         * tried, the deterministic restart needs a changed cover to retry. */
        int restart = round && round % RESTART_INTERVAL == 0 && !restarted ? workers - 1 : -1;
        if (portfolio) assign_portfolio(trials, workers, round, restart, wins, runs);
        JointBatch batch = {out, points, outputs, round, restart, bytes / workers - overhead,
                            stop, fast, trials};
        int used = 0, winner = -1;
        ccubes_parallel_for_counted(0, workers, workers, true, run_joint_trials, &batch, &used);
        for (int i = 0; i < workers; ++i)
            if (trials[i].improved &&
                (winner < 0 || better_trial(&trials[i].gain, &trials[winner].gain))) winner = i;
        if (portfolio) {
            for (int m = 0; m < JOINT_METHODS; ++m) {
                wins[m] *= 0.75;
                runs[m] *= 0.75;
            }
            for (int i = 0; i < workers; ++i) runs[trials[i].method]++;
            if (winner >= 0) {
                int method = trials[winner].method;
                wins[method]++;
                int before = trials[winner].gain.products, tried = 0, merged = 0;
                /* Try the best donor from each other strategy. Bound the
                 * serial work and retain the original winner on any tie. */
                uint64_t spare = bytes - overhead * workers;
                for (int i = 0; i < workers; ++i) if (trials[i].improved)
                    spare -= trials[i].gain.connections * width * sizeof(int);
                for (int m = 0; m < JOINT_METHODS && ccubes_monotonic_nanoseconds() < stop; ++m) {
                    int donor = -1;
                    for (int i = 0; i < workers; ++i)
                        if (i != winner && trials[i].improved && trials[i].method == m &&
                            (donor < 0 || better_trial(&trials[i].gain, &trials[donor].gain))) donor = i;
                    if (donor < 0) continue;
                    ++tried;
                    if (combine_trials(trials+winner, trials+donor, points, width, outputs,
                                       spare/2, stop, (uint32_t)round * 31u + m + 1)) {
                        ++merged;
                        wins[m] += 0.5;
                    }
                }
                fprintf(stderr, "CCUBES_JOINT_MERGE round=%d method=%d tried=%d accepted=%d products=%d->%d\n",
                        round, method, tried, merged, before, trials[winner].gain.products);
            }
        }
        if (winner >= 0) {
            JointTrial *best = trials + winner;
            for (int o = 0; o < outputs; ++o) {
                free(out[o].solution);
                out[o].solution = best->data[o].replacement;
                out[o].solmin = best->data[o].count;
                out[o].pi_chart_optimal = false;
            }
            JointImprovement gain = best->gain;
            if (!joint->initial) {
                joint->initial = gain.initial;
                joint->initial_literals = gain.initial_literals;
            }
            joint->installed = true;
            joint->products = gain.products;
            joint->literals = gain.literals;
            joint->connections = gain.connections;
            fprintf(stderr, "CCUBES_JOINT_REDISTRIBUTION before=%d products=%d before_literals=%llu "
                    "literals=%llu passes=%d seconds=%.6f round=%d workers=%d winner=%d connections=%llu\n",
                    gain.initial, gain.products, (unsigned long long)gain.initial_literals,
                    (unsigned long long)gain.literals, gain.passes,
                    (ccubes_monotonic_nanoseconds() - now) / 1e9, round, used, winner,
                    (unsigned long long)gain.connections);
        }
        if (round) {
            stalled = winner < 0 ? stalled + 1 : 0;
            restarted = winner < 0 && (restarted || restart >= 0);
            fprintf(stderr, "CCUBES_JOINT_ROUND round=%d workers=%d winner=%d elapsed=%.6f "
                            "restart_trial=%d stalled=%d\n",
                    round, used, winner, (ccubes_monotonic_nanoseconds() - start) / 1e9,
                    restart, stalled);
        }
        for (int i = 0; i < workers; ++i) if (i != winner && trials[i].improved)
            for (int o = 0; o < outputs; ++o) free(trials[i].data[o].replacement);
        uint64_t peak = 0;
        int initial = 0;
        for (int i = 0; i < workers; ++i) {
            if (trials[i].gain.peak_bytes > peak) peak = trials[i].gain.peak_bytes;
            if (trials[i].gain.initial > initial) initial = trials[i].gain.initial;
        }
        free(data);
        free(trials);
        /* No worker owns the incumbent here. Archive even an unchanged
         * winner at a round boundary, independently of wall snapshots. */
        ok = checkpoint_joint(options, out, care, width, outputs, round+1, false, bytes);
        if (ok && round && progress && options->joint_checkpoint_rounds &&
            round % options->joint_checkpoint_rounds == 0)
            ok = checkpoint_joint(options, out, care, width, outputs, round+1, true, bytes);
        if (stalled >= patience) break;
        if (!round) {
            if (initial < 2 || !peak) break;
            workers = ccubes_effective_thread_count(threads);
            if (workers > initial) workers = initial;
            /* Allow room for larger incidence lists and new attachments. */
            uint64_t per_worker = peak > bytes / 2 ? bytes : peak * 2;
            while (workers > 1 && (bytes / workers <= overhead || bytes / workers - overhead < per_worker)) --workers;
        }
    }
    fprintf(stderr, "CCUBES_JOINT_STOP reason=%s stalled=%d\n",
            !ok ? "checkpoint-error" : stalled >= patience ? "stagnation" :
            ccubes_monotonic_nanoseconds() >= end ? "deadline" : "resource-or-trivial", stalled);
    free(care);
    joint_points_destroy(points);
    return ok;
}

static void report_joint(const JointResult *r, bool ordinary, bool preserve_counts) {
    if (!r->initial) return;
    fprintf(stderr, "%s scalar_products=%d products=%d connections=%llu pool=%d "
                    "incumbent=%s scalar_literals=%llu literals=%llu preserve_counts=%d\n",
            ordinary ? "CCUBES_ORDINARY_JOINT" : "CCUBES_IPC_JOINT",
            r->initial, r->products, (unsigned long long)r->connections, r->pool,
            r->installed ? "joint" : "scalar", (unsigned long long)r->initial_literals,
            (unsigned long long)r->literals, preserve_counts);
}

/* For one output only the cheapest support for an ON mask matters.
 * Recover its signs from any ON row in the mask. */
enum {
    FAST_COLUMNS = 256,
    FAST_WORK = 262144,
    FAST_LARGE_WORK = 33554432,
    FAST_EXCHANGE_WORK = 4194304,
    FAST_EXCHANGES = 64
};
typedef struct {
    uint64_t cover[FAST_COLUMNS], support[FAST_COLUMNS];
    int cost[FAST_COLUMNS], count;
    uint64_t work, limit;
    int before, after;
    bool generated, solved;
    int cheapest[64];
    uint64_t witness[64];
} FastChart;

/* Restrict the exchange, never the OFF set. Keep wide input and row
 * indices in the original coordinates for validation and publication. */
enum { FAST_ROW_WORDS = 16 };
typedef struct {
    int inputs[64], rows[64], width, count, fixed, literals, pass;
    int *position; /* Optional original-to-compact map for wide inputs. */
    bool keep[LITERAL_COVER_MAX_TERMS];
    uint64_t columns[64];
} FastWindow;

/* Reserve setup work before scanning a batch. All exchanges together
 * consume at most half the finishing budget before ordering and search. */
static bool fast_setup_charge(FastChart *chart, int units) {
    if (chart->work + units > chart->limit) return false;
    chart->work += units;
    return true;
}

static uint64_t fast_full_word(int rows, int word) {
    int tail = rows - 64 * word;
    return tail >= 64 ? UINT64_MAX : UINT64_MAX >> (64 - tail);
}

/* Freeze products until the residual fits one word. Start with the
 * broadest ones, then give those a chance to change. Later trials use
 * different deterministic orders to expose other groups for replacement. */
static bool fast_residual(const PIstorage *pi, const WeightedMMCSPreparedRows *p,
                          FastWindow *v, FastChart *chart, const bool *defer) {
    int k = pi->solmin, words = p->on_column_words;
    uint64_t remaining[FAST_ROW_WORDS];
    uint64_t masks[LITERAL_COVER_MAX_TERMS][FAST_ROW_WORDS];
    for (int w = 0; w < words; ++w) remaining[w] = fast_full_word(p->on_rows, w);
    for (int j = 0; j < k; ++j) {
        memcpy(masks[j], remaining, words * sizeof(uint64_t));
        for (int i = 0; i < p->ninputs; ++i) {
            int value = pi->solution[i * k + j];
            if (!value) continue;
            for (int w = 0; w < words; ++w) {
                uint64_t ones = p->on_columns[i * words + w];
                masks[j][w] &= value == 2 ? ones : ~ones;
            }
        }
    }
    unsigned rank[LITERAL_COVER_MAX_TERMS];
    if (v->pass >= 2) {
        /* Local xorshift32 stream, independent of scheduling and CLI seed. */
        uint32_t seed = 134775813u * (v->pass + 1);
        for (int j = 0; j < k; ++j) {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            rank[j] = seed;
        }
    }
    int open = p->on_rows;
    while (open > 64 || k - v->fixed > 64) {
        if (!fast_setup_charge(chart, k * words)) return false;
        int best = -1, gain = 0;
        for (int j = 0; j < k; ++j) {
            if (v->keep[j]) continue;
            int hits = 0;
            for (int w = 0; w < words; ++w)
                hits += __builtin_popcountll(masks[j][w] & remaining[w]);
            if (!hits) continue;
            if (best < 0 || (v->pass >= 2 ? rank[j] > rank[best] :
                             defer[j] != defer[best] ? !defer[j] : hits > gain)) {
                best = j;
                gain = hits;
            }
        }
        if (best < 0) return false;
        v->keep[best] = true;
        ++v->fixed;
        open -= gain;
        for (int w = 0; w < words; ++w) remaining[w] &= ~masks[best][w];
    }
    for (int w = 0; w < words; ++w)
        for (uint64_t m = remaining[w]; m; m &= m - 1)
            v->rows[v->count++] = 64 * w + __builtin_ctzll(m);
    return v->count && k > v->fixed;
}

static uint64_t fast_on_column(const PIstorage *pi, const WeightedMMCSPreparedRows *p,
                               const FastWindow *v, int input) {
    if (!v->fixed) return p->on_columns[input];
    uint64_t mask = 0;
    for (int r = 0; r < v->count; ++r)
        if (pi->ON_set[v->rows[r] * p->ninputs + input] == 2)
            mask |= UINT64_C(1) << r;
    return mask;
}

/* Equivalent or complementary columns on the residual ON points and all
 * OFF points may use the same position. Only the covered points matter
 * because reconstruction takes each sign from a covered ON row. */
static bool fast_add_input(const PIstorage *pi, const WeightedMMCSPreparedRows *p,
                           FastWindow *v, int input, FastChart *chart) {
    uint64_t mask = fast_on_column(pi, p, v, input);
    const int words = p->off_column_words;
    for (int i = 0; i < v->width; ++i) {
        if (!fast_setup_charge(chart, 1)) return false;
        uint64_t diff = mask ^ v->columns[i];
        if (diff && diff != fast_full_word(v->count, 0)) continue;
        int w = 0;
        for (; w < words; ++w) {
            if (!fast_setup_charge(chart, 1)) return false;
            uint64_t xor_bits = p->off_columns[input * words + w] ^
                                p->off_columns[v->inputs[i] * words + w];
            if (xor_bits != (diff ? fast_full_word(p->off_rows, w) : 0)) break;
        }
        if (w == words) {
            v->position[input] = i;
            return true;
        }
    }
    if (v->width == 64) return false;
    v->position[input] = v->width;
    v->inputs[v->width] = input;
    v->columns[v->width++] = mask;
    return true;
}

static bool fast_window(const PIstorage *pi, const WeightedMMCSPreparedRows *p,
                        FastWindow *v, FastChart *chart, const bool *defer) {
    int k = pi->solmin, width = p->ninputs;
    if (p->on_rows > 64 || k > 64) {
        if (!fast_residual(pi, p, v, chart, defer)) return false;
    } else {
        v->count = p->on_rows;
        for (int r = 0; r < v->count; ++r) v->rows[r] = r;
    }
    if (width <= 64) {
        v->width = width;
        for (int i = 0; i < width; ++i) {
            v->inputs[i] = i;
            v->columns[i] = fast_on_column(pi, p, v, i);
        }
    } else {
        /* Preserve every input used by a replaceable product first. */
        for (int i = 0; i < width; ++i) {
            v->position[i] = -1;
            for (int j = 0; j < k; ++j) {
                if (v->keep[j] || !pi->solution[i * k + j]) continue;
                if (!fast_add_input(pi, p, v, i, chart)) return false;
                break;
            }
        }
        for (int i = 0; i < width && v->width < 64; ++i)
            if (v->position[i] < 0 && !fast_add_input(pi, p, v, i, chart)) return false;
    }
    for (int j = 0; j < k; ++j) if (v->keep[j])
        for (int i = 0; i < width; ++i) v->literals += pi->solution[i * k + j] != 0;
    return true;
}

static bool fast_offer(FastChart *c, uint64_t on, uint64_t support) {
    int cost = __builtin_popcountll(support);
    /* Check the worst case before mutating the chart. Charge only the
     * comparisons actually made when a column is discarded early. */
    if (c->work + c->count + 1 + __builtin_popcountll(on) > c->limit) return false;
    ++c->work;
    for (int i = 0; i < c->count;) {
        ++c->work;
        if (c->cost[i] <= cost && !(on & ~c->cover[i])) return true;
        if (cost <= c->cost[i] && !(c->cover[i] & ~on)) {
            int last = --c->count;
            c->cover[i] = c->cover[last];
            c->support[i] = c->support[last];
            c->cost[i] = c->cost[last];
        } else ++i;
    }
    if (c->count == FAST_COLUMNS) return false;
    for (uint64_t rows = on; rows; rows &= rows - 1) {
        ++c->work;
        int r = __builtin_ctzll(rows);
        if (!c->witness[r] || cost < c->cheapest[r]) {
            c->cheapest[r] = cost;
            c->witness[r] = on;
        }
    }
    c->cover[c->count] = on;
    c->support[c->count] = support;
    c->cost[c->count++] = cost;
    return true;
}

/* A useful literal excludes a remaining OFF point and retains some ON
 * points. Once no OFF point remains, every further restriction is dominated.
 * Unlike a shortest separator per anchor, a longer cube here can connect ON
 * rows that the shorter choices cover separately. */
static bool fast_extend(FastChart *c, const WeightedMMCSPreparedRows *p, const FastWindow *v,
                        int first, int left, uint64_t support, uint64_t on, const uint64_t *off,
                        unsigned active) {
    const int words = p->off_column_words;
    uint64_t rest[FAST_ROW_WORDS];
    for (int i = first; i < v->width; ++i) {
        uint64_t next = support | (UINT64_C(1) << i);
        const uint64_t *column = p->off_columns + v->inputs[i] * words;
        for (int sign = 0; sign < 2; ++sign) {
            uint64_t a = on & (sign ? v->columns[i] : ~v->columns[i]);
            /* Empty OFF words stay empty in every descendant. */
            int scans = a ? __builtin_popcount(active) : 1;
            if (c->work + scans > c->limit) return false;
            c->work += scans;
            if (!a) continue;
            unsigned pending = 0;
            uint64_t excluded = 0;
            for (unsigned m = active; m; m &= m - 1) {
                int w = __builtin_ctz(m);
                rest[w] = off[w] & (sign ? column[w] : ~column[w]);
                if (rest[w]) pending |= 1u << w;
                excluded |= off[w] ^ rest[w];
            }
            if (!excluded) continue;
            /* Every descendant covers a subset of a. If an OFF point
             * remains, it also needs at least one more literal. A cached
             * witness remains valid after replacement by a cheaper superset. */
            int r = __builtin_ctzll(a);
            int lower = __builtin_popcountll(next) + (pending != 0);
            if (!(a & ~c->witness[r]) && c->cheapest[r] <= lower)
                continue;
            if (!pending) {
                if (!fast_offer(c, a, next)) return false;
            } else if (left > 1 && !fast_extend(c, p, v, i + 1, left - 1, next, a, rest, pending))
                return false;
        }
    }
    return true;
}

/* Put the rows with the fewest choices first for the packing bound.
 * Keep the original masks for reconstructing the selected cubes. */
static void fast_order_rows(const FastChart *c, int rows, uint64_t *bits) {
    int degree[64] = {0}, order[64];
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < c->count; ++j) degree[i] += (c->cover[j] >> i) & 1;
        int pos = i;
        while (pos && degree[order[pos - 1]] > degree[i]) {
            order[pos] = order[pos - 1];
            --pos;
        }
        order[pos] = i;
    }
    for (int j = 0; j < c->count; ++j) {
        bits[j] = 0;
        for (int i = 0; i < rows; ++i)
            bits[j] |= ((c->cover[j] >> order[i]) & 1) << i;
    }
}

static int fast_accept(PIstorage *pi, const WeightedMMCSPreparedRows *p, int *candidate,
                       int total, int before, size_t scratch) {
    int width = p->ninputs;
    if (progressive_solution_is_valid_prepared(p, total, candidate)) {
        ProgressiveLiteralPolishStats stats;
        progressive_literal_polish(p, total, candidate, 1, PROGRESSIVE_LITERAL_POLISH_NODES,
                                   scratch, &stats);
        int after = 0;
        for (int i = 0; i < width * total; ++i) after += candidate[i] != 0;
        if ((total < pi->solmin || (total == pi->solmin && after < before)) &&
            progressive_solution_is_valid_prepared(p, total, candidate)) {
            free(pi->solution);
            pi->solution = candidate;
            pi->solmin = total;
            pi->pi_chart_optimal = false;
            return after;
        }
    }
    free(candidate);
    return before;
}

#include "ipc_full_chart.inc"
#include "ipc_large_chart.inc"

static int fast_install(PIstorage *pi, const WeightedMMCSPreparedRows *p, const FastWindow *v,
                        const FastChart *chart, const int *selected, int k, int before, size_t scratch) {
    int width = p->ninputs, total = k + v->fixed;
    int *candidate = calloc((size_t)width * total, sizeof(int));
    if (!candidate) return before;
    int pos = 0;
    for (int j = 0; j < pi->solmin; ++j) {
        if (!v->keep[j]) continue;
        for (int i = 0; i < width; ++i)
            candidate[i * total + pos] = pi->solution[i * pi->solmin + j];
        ++pos;
    }
    for (int j = 0; j < k; ++j) {
        int col = selected[j];
        const int *row = pi->ON_set + v->rows[__builtin_ctzll(chart->cover[col])] * width;
        for (uint64_t m = chart->support[col]; m; m &= m - 1) {
            int i = v->inputs[__builtin_ctzll(m)];
            candidate[i * total + pos] = row[i];
        }
        ++pos;
    }
    return fast_accept(pi, p, candidate, total, before, scratch);
}

/* Each trial shares the generation and chart allowance with the previous
 * one. The incumbent stays intact until the whole replacement is valid. */
static uint64_t fast_exchange(PIstorage *pi, const WeightedMMCSPreparedRows *p,
                              const ProgressiveCoverOptions *options, size_t scratch,
                              const FastWindow *v, FastChart *chart, uint64_t budget) {
    int width = p->ninputs, original = pi->solmin, k = original - v->fixed;
    uint64_t bits[FAST_COLUMNS], off[FAST_ROW_WORDS];
    int selected[64], before = 0;
    const uint64_t on = fast_full_word(v->count, 0);
    for (int w = 0; w < p->off_column_words; ++w) off[w] = fast_full_word(p->off_rows, w);
    for (int j = 0; j < original; ++j) {
        if (v->keep[j]) continue;
        uint64_t mask = on, support = 0;
        for (int i = 0; i < width; ++i) {
            int value = pi->solution[i * original + j];
            if (!value) continue;
            ++before;
            int pos = v->position ? v->position[i] : i;
            support |= UINT64_C(1) << pos;
            uint64_t ones = v->columns[pos];
            if (v->inputs[pos] != i &&
                pi->ON_set[v->rows[0] * width + i] != pi->ON_set[v->rows[0] * width + v->inputs[pos]])
                ones = ~ones;
            mask &= value == 2 ? ones : ~ones;
        }
        if (mask) fast_offer(chart, mask, support);
    }
    int limit = options->greedy_max_support > 0 ? options->greedy_max_support : v->width;
    /* Obtain cheap witnesses before trying deeper branches. */
    int first = limit < 3 ? limit : 3;
    unsigned active = (1u << p->off_column_words) - 1;
    bool generated = fast_extend(chart, p, v, 0, first, 0, on, off, active);
    if (generated && limit > first)
        generated = fast_extend(chart, p, v, 0, limit, 0, on, off, active);
    chart->generated = generated;
    uint64_t used = chart->work + 2 * chart->count * v->count + v->count * v->count;
    /* The ordering costs at most 2*256*64 + 64*64 units. Each exchange
     * starts with at least half of FAST_WORK, at most half used to generate. */
    fast_order_rows(chart, v->count, bits);
    const PIChartView view = {bits, 1, 64, v->count, chart->count};
    LiteralCoverResult r = literal_cover_minimize(&view, chart->cost, &k, before, selected,
                                                  budget - used, scratch);
    chart->solved = r.complete;
    chart->before = before + v->literals;
    chart->after = chart->before;
    if (k + v->fixed < original || r.literals < (uint64_t)before)
        chart->after = fast_install(pi, p, v, chart, selected, k, chart->before, scratch);
    return used + r.work;
}

static void fast_scalar_finish(PIstorage *pi, int width, const ProgressiveCoverOptions *options) {
    const int original = pi->solmin, rows = pi->ON_minterms, off_rows = pi->OFF_minterms;
    if (!pi->solution || original < 2 || original > LITERAL_COVER_MAX_TERMS || width < 1 ||
        rows < 1 || rows > 64 * FAST_ROW_WORDS || off_rows < 1 || off_rows > 64 * FAST_ROW_WORDS)
        return;
    const int ow = 1 + (rows - 1) / 64, fw = 1 + (off_rows - 1) / 64;
    /* Keep the original one-word allowance. Larger problems also pay
     * for row preparation, frozen masks and remapping the incumbent. */
    const bool large = rows > 64 || off_rows > 64 || width > 64 || original > 64;
    const uint64_t allowance = large ? FAST_LARGE_WORK : FAST_WORK;
    uint64_t setup = (uint64_t)original * width;
    if (large)
        setup = (uint64_t)width * (rows + off_rows + original * (ow + 3));
    if (setup > FAST_WORK / 4) return;
    uint64_t memory = options->memory_budget_bytes / 3;
    if (memory > PROGRESSIVE_LITERAL_COVER_BYTES) memory = PROGRESSIVE_LITERAL_COVER_BYTES;
    size_t reserved = sizeof(FastChart) + sizeof(FastWindow) + FAST_COLUMNS * sizeof(uint64_t) +
        (FAST_ROW_WORDS + LITERAL_COVER_MAX_TERMS * FAST_ROW_WORDS) * sizeof(uint64_t) +
        sizeof(uint64_t) * ((rows + off_rows) * (1 + (width - 1) / 64) + (ow + fw) * width) +
        (ow + 2) * width * sizeof(uint32_t) + ((original + 1) * width + 64) * sizeof(int);
    if (memory <= reserved) return;
    const size_t scratch = (size_t)memory - reserved;
    const uint64_t start = ccubes_monotonic_nanoseconds();
    WeightedMMCSPreparedRows p;
    if (!bounded_mmcs_prepare_binary_rows(pi, width, &p)) return;
    int *position = width > 64 ? malloc((size_t)width * sizeof(int)) : NULL;
    if (width > 64 && !position) {
        bounded_mmcs_prepared_rows_destroy(&p);
        return;
    }
    bool defer[LITERAL_COVER_MAX_TERMS] = {false};
    uint64_t budget = allowance, generation = allowance / 2;
    int attempts = 0, before = 0, after = 0, columns = 0, active = 0, fixed = 0, inputs = 0;
    bool complete = true, solved = true;
    for (int pass = 0; pass < FAST_EXCHANGES; ++pass) {
        if (budget < FAST_WORK / 2 || generation <= setup) break;
        /* Leave room to change the frozen set after a difficult chart. */
        uint64_t trial = budget;
        if ((rows > 64 || pi->solmin > 64) && trial > FAST_EXCHANGE_WORK)
            trial = FAST_EXCHANGE_WORK;
        FastChart chart = {.work = setup, .limit = generation < trial / 2 ? generation : trial / 2};
        FastWindow v = {.position = position, .pass = pass};
        if (!fast_window(pi, &p, &v, &chart, defer) || chart.work >= chart.limit) {
            budget -= chart.work;
            break;
        }
        budget -= fast_exchange(pi, &p, options, scratch, &v, &chart, trial);
        complete &= chart.generated;
        if (!pass) {
            before = chart.before;
            columns = chart.count;
            active = v.count;
            fixed = v.fixed;
            inputs = v.width;
        }
        after = chart.after;
        ++attempts;
        solved &= chart.solved;
        generation -= chart.work;
        if (!v.fixed) break;
        if (!pass) {
            /* Installation places the frozen products first. Otherwise
             * the original indices still refer to those products. */
            if (chart.after == chart.before && pi->solmin == original)
                memcpy(defer, v.keep, sizeof(defer));
            else memset(defer, true, (size_t)v.fixed * sizeof(*defer));
        }
    }
    if (attempts) {
        after = full_finish(pi, &p, options->greedy_max_support, after, scratch);
        fprintf(stderr, "CCUBES_IPC_FAST_COVER columns=%d cover=%d->%d literals=%d->%d "
                        "generation=%s chart=%s rows=%d fixed=%d inputs=%d attempts=%d work=%llu seconds=%.6f\n",
                columns, original, pi->solmin, before, after,
                complete ? "complete" : "limited", solved ? "complete" : "limited",
                active, fixed, inputs, attempts, (unsigned long long)(allowance - budget),
                (ccubes_monotonic_nanoseconds() - start) / 1e9);
    }
    free(position);
    bounded_mmcs_prepared_rows_destroy(&p);
}

bool progressive_finish_outputs(PIstorage *out, int width, int outputs, bool binary_points,
                                const ProgressiveCoverOptions *options, ProgressiveCoverResult *results) {
    JointResult result = {0};
    if (options->joint_resume) {
        bool ok = redistribute(out, width, outputs, options->requested_threads, options, &result);
        if (ok) report_joint(&result, false, false);
        return ok;
    }
    JointSource source = binary_points ? JOINT_IPC_POINTS : JOINT_IPC_PATTERNS;
    JointPool pool = {0};
    joint_finish(out, width, outputs, options, false, source, &result, &pool, NULL, false);
    if (binary_points)
        polish_binary_outputs(out, width, outputs, 1, &result, true, options->memory_budget_bytes);
    if (binary_points && results) {
        select_literal_candidates(out, width, outputs, &result, results, options->memory_budget_bytes, false);
        select_literal_candidates(out, width, outputs, &result, results, options->memory_budget_bytes, true);
    }
    /* Compare against the completed pair pass. The staged cover was
     * validated before and after polishing on the normalized point set. */
    if (binary_points && outputs == 1 && results && results->exchange_candidate) {
        int k = results->exchange_terms, current = out->solmin;
        int before = 0, after = 0;
        for (int i = 0; i < width * current; ++i) before += out->solution[i] != 0;
        for (int i = 0; i < width * k; ++i) after += results->exchange_candidate[i] != 0;
        if (k < current || (k == current && after < before)) {
            free(out->solution);
            out->solution = results->exchange_candidate;
            results->exchange_candidate = NULL;
            out->solmin = k;
            out->pi_chart_optimal = false;
        }
    }
    if (pool.patterns) {
        JointResult proposal = {0};
        ProgressiveCoverOptions limits = *options;
        limits.memory_budget_bytes /= 8;
        if (limits.memory_budget_bytes > PROGRESSIVE_LITERAL_COVER_BYTES)
            limits.memory_budget_bytes = PROGRESSIVE_LITERAL_COVER_BYTES;
        if (limits.memory_budget_bytes && result.products <= LITERAL_COVER_MAX_TERMS)
            joint_finish(out, width, outputs, &limits, false, source, &proposal, &pool, results, true);
        if (proposal.installed) {
            result.products = proposal.products;
            result.literals = proposal.literals;
            result.connections = proposal.connections;
            result.pool = proposal.pool;
            result.installed = true;
        }
        free(pool.patterns);
    }
    /* The CLI selects stalled-recovery stopping only for --ipc-fast. */
    if (binary_points && outputs == 1 && options->stop_on_stalled_recovery &&
        options->master_backend == PROGRESSIVE_MASTER_NATIVE)
        fast_scalar_finish(out, width, options);
    if (binary_points)
        polish_joint_minterms(out, width, outputs, options->memory_budget_bytes, &result);
    if (binary_points && !redistribute(out, width, outputs, options->requested_threads, options, &result))
        return false;
    report_joint(&result, false, false);
    return true;
}

void ordinary_binary_finish(PIstorage *out, int width, int outputs, int threads,
                            bool preserve_counts) {
    JointResult result = {0};
    if (outputs > 1) {
        ProgressiveCoverOptions options;
        progressive_cover_options_default(&options, width, width, 2);
        joint_finish(out, width, outputs, &options, preserve_counts, JOINT_ORDINARY,
                     &result, NULL, NULL, false);
    }
    polish_binary_outputs(out, width, outputs, threads, &result, false, 0);
    /* Score pairs against the already accepted single-cube result. */
    polish_binary_outputs(out, width, outputs, 1, &result, true, 0);
    if (!preserve_counts) redistribute(out, width, outputs, threads, NULL, &result);
    report_joint(&result, true, preserve_counts);
}
