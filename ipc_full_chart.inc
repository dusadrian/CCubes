/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */

/* A sequence of one-word exchanges cannot move products on opposite
 * sides of every partition together. For modest input widths build one
 * chart on the original rows and try a bounded joint replacement. */
#include <math.h>

enum {
    FULL_ROWS = 256, FULL_WORDS = FULL_ROWS / 64,
    FULL_WIDTH = 16, FULL_COLUMNS = 1024,
    FULL_GENERATION = 16777216, FULL_SEARCH = 268435456,
    FULL_DEPTH = 32
};

typedef struct {
    uint64_t points[FULL_WORDS];
    unsigned support, value;
    int cost;
} FullCube;

typedef struct {
    NsatBudget budget;
    FullCube *cubes;
    int count, rows, target, terms, literals;
    bool limited;
    int selected[LITERAL_COVER_MAX_TERMS];
} FullChart;

/* Try supports in increasing cost. For a support, equal projections
 * form a single cube. Reject a whole group if any OFF row projects
 * there. A previously retained superset is always at least as cheap. */
static bool full_generate(FullChart *c, const PIstorage *pi, int width, int limit) {
    NsatBudget *b = &c->budget;
    int rows = c->rows, off = pi->OFF_minterms, words = (rows + 63) / 64;
    unsigned end = 1u << width;
    unsigned points[FULL_ROWS + FAST_ROW_WORDS * 64];
    FullCube group[FULL_ROWS];
    int *index = nsat_alloc(b, end, sizeof(int));
    if (!index) return false;
    bool complete = false;
    if (!nsat_work(b, end + (rows + off) * width)) goto done;
    memset(index, 0, end * sizeof(int));
    for (int i = 0; i < rows + off; ++i) {
        const int *p = i < rows ? pi->ON_set + i * width : pi->OFF_set + (i - rows) * width;
        unsigned v = 0;
        for (int j = 0; j < width; ++j) if (p[j] == 2) v |= 1u << j;
        points[i] = v;
    }
    for (int cost = 1; cost <= limit; ++cost) {
        if (!nsat_work(b, end)) goto done;
        for (unsigned mask = 1; mask < end; ++mask) {
            if (__builtin_popcount(mask) != cost) continue;
            if (!nsat_work(b, 2 * (rows + off))) goto done;
            for (int i = rows; i < rows + off; ++i) index[points[i] & mask] = -1;
            int n = 0;
            for (int i = 0; i < rows; ++i) {
                unsigned v = points[i] & mask;
                if (index[v] < 0) continue;
                if (!index[v]) {
                    group[n] = (FullCube){.support = mask, .value = v, .cost = cost};
                    index[v] = ++n;
                }
                group[index[v] - 1].points[i / 64] |= UINT64_C(1) << (i % 64);
            }
            for (int i = 0; i < n; ++i) {
                FullCube *cube = &group[i];
                int j = 0;
                for (; j < c->count; ++j) {
                    int w = 0;
                    while (w < words && !(cube->points[w] & ~c->cubes[j].points[w])) ++w;
                    if (w == words) break;
                }
                if (!nsat_work(b, (j + 1) * words)) goto done;
                if (j != c->count) continue;
                if (c->count == FULL_COLUMNS) goto done;
                c->cubes[c->count++] = *cube;
            }
            for (int i = 0; i < rows + off; ++i) index[points[i] & mask] = 0;
        }
    }
    complete = c->count > 0;
done:
    nsat_free(b, index, end * sizeof(int));
    return complete;
}

/* Each basic variable equals a constant plus a linear combination of
 * nonbasic variables. Row zero is literal cost. Initially the slacks
 * are coverage minus one, and target minus the number of products.
 * The dual simplex method repairs negative slacks, including those
 * introduced when a fractional product is required or excluded.
 *
 * Floating-point decisions only guide this heuristic. Never publish
 * a bound from this search. Recheck the candidate with integer masks. */
typedef struct {
    int basic[FULL_ROWS + 2 + FULL_DEPTH], nonbasic[FULL_COLUMNS + 1];
    double data[];
} FullTable;

static const double full_eps = 1e-7;

static bool full_pivot(FullChart *c, FullTable *t, int rows, int r, int j) {
    int stride = c->count + 1;
    double *row = t->data + r * stride;
    double inv = 1 / row[j];
    row[j] = -1;
    for (int h = 0; h < stride; ++h) row[h] *= -inv;
    for (int i = 0; i < rows; ++i) {
        double *p = t->data + i * stride;
        if (i == r || fabs(p[j]) < 1e-10) continue;
        if (!nsat_work(&c->budget, stride)) return false;
        double a = p[j];
        p[j] = 0;
        for (int h = 0; h < stride; ++h) p[h] += a * row[h];
    }
    int temp = t->basic[r];
    t->basic[r] = t->nonbasic[j];
    t->nonbasic[j] = temp;
    return true;
}

static void full_visit(FullChart *c, FullTable *t, int depth) {
    NsatBudget *b = &c->budget;
    int rows = c->rows + 2 + depth, stride = c->count + 1;
    double *cost = t->data;
    for (;;) {
        if (!nsat_work(b, 2 * (rows + stride))) return;
        /* With a smaller target, even a more expensive cover wins.
         * Once a witness fits, look for cheaper witnesses at this target. */
        if (c->target >= c->terms && cost[0] > c->literals - 1 + full_eps) return;
        int r = 0;
        for (int i = 1; i < rows; ++i) {
            double v = t->data[i * stride];
            if (!isfinite(v)) {
                c->limited = true;
                return;
            }
            if (v < -full_eps && (!r || v < t->data[r * stride] - full_eps)) r = i;
        }
        if (!r) break;
        const double *row = t->data + r * stride;
        double best = INFINITY;
        int enter = 0;
        for (int j = 1; j < stride; ++j) {
            if (row[j] <= full_eps) continue;
            double ratio = cost[j] / row[j];
            if (ratio < best - full_eps ||
                (fabs(ratio - best) <= full_eps && row[j] > row[enter])) {
                best = ratio;
                enter = j;
            }
        }
        if (!enter || !full_pivot(c, t, rows, r, enter)) return;
    }

    int branch = 0, k = 0, literals = 0, selected[LITERAL_COVER_MAX_TERMS];
    double distance = 1;
    for (int i = 1; i < rows; ++i) {
        int j = t->basic[i];
        if (j >= c->count) continue;
        double value = t->data[i * stride];
        if (value >= 1 - full_eps) {
            if (k == c->target) return;
            selected[k++] = j;
            literals += c->cubes[j].cost;
        } else if (value > full_eps && fabs(value - 0.5) < distance) {
            distance = fabs(value - 0.5);
            branch = i;
        }
    }
    if (!branch) {
        if (!k || k > c->terms || (k == c->terms && literals >= c->literals)) return;
        uint64_t covered[FULL_WORDS] = {0};
        for (int j = 0; j < k; ++j)
            for (int w = 0; w < FULL_WORDS; ++w) covered[w] |= c->cubes[selected[j]].points[w];
        for (int w = 0; w * 64 < c->rows; ++w)
            if (covered[w] != fast_full_word(c->rows, w)) return;
        c->terms = k;
        c->literals = literals;
        memcpy(c->selected, selected, k * sizeof(int));
        return;
    }
    if (depth == FULL_DEPTH) {
        c->limited = true;
        return;
    }
    /* Copy the parent basis and append either x - 1 or -x as a slack.
     * The positive objective permits every chosen x to be set to one. */
    size_t bytes = sizeof(*t) + (rows + 1) * stride * sizeof(double);
    FullTable *child = nsat_alloc(b, 1, bytes);
    if (!child) return;
    for (int sign = 1; sign >= -1; sign -= 2) {
        if (!nsat_work(b, bytes / sizeof(double))) break;
        memcpy(child, t, bytes - stride * sizeof(double));
        child->basic[rows] = c->count + rows;
        double *p = child->data + rows * stride;
        for (int j = 0; j < stride; ++j) p[j] = sign * t->data[branch * stride + j];
        if (sign > 0) --p[0];
        full_visit(c, child, depth + 1);
    }
    nsat_free(b, child, bytes);
}

static void full_target(FullChart *c, int target) {
    int rows = c->rows + 2, stride = c->count + 1;
    size_t bytes = sizeof(FullTable) + rows * stride * sizeof(double);
    if (!nsat_work(&c->budget, rows * stride)) return;
    FullTable *t = nsat_alloc(&c->budget, 1, bytes);
    if (!t) return;
    memset(t, 0, bytes);
    c->target = target;
    for (int j = 1; j < stride; ++j) {
        t->nonbasic[j] = j - 1;
        t->data[j] = c->cubes[j - 1].cost;
    }
    for (int i = 1; i < rows; ++i) {
        t->basic[i] = c->count + i;
        double *p = t->data + i * stride;
        p[0] = i > c->rows ? target : -1;
        for (int j = 1; j < stride; ++j) {
            const FullCube *cube = &c->cubes[j - 1];
            p[j] = i > c->rows ? -1 : (int)((cube->points[(i - 1) / 64] >> ((i - 1) % 64)) & 1);
        }
    }
    full_visit(c, t, 0);
    nsat_free(&c->budget, t, bytes);
}

/* Reserve work for minimizing literals even when the attempt to remove
 * a product runs out of work. Return effort spent on smaller targets. */
static uint64_t full_search(FullChart *c, uint64_t work, size_t memory) {
    NsatBudget *b = &c->budget;
    NsatLimits limits = {.work = work / 4, .memory_bytes = memory,
                         .poll = b->limits.poll, .context = b->limits.context};
    *b = (NsatBudget){.limits = limits};
    while (c->terms > 1 && b->status == NSAT_OK) {
        int k = c->terms;
        full_target(c, k - 1);
        if (c->terms == k) break;
    }
    uint64_t smaller = b->stats.work;
    c->limited |= b->status != NSAT_OK;
    limits.work = work - smaller;
    *b = (NsatBudget){.limits = limits};
    full_target(c, c->terms);
    c->limited |= b->status != NSAT_OK;
    return smaller;
}

static int full_finish(PIstorage *pi, const WeightedMMCSPreparedRows *p, int limit,
                       int before, size_t scratch) {
    int width = p->ninputs, original = pi->solmin;
    if (p->on_rows <= 64 || p->on_rows > FULL_ROWS || width > FULL_WIDTH || original < 2)
        return before;
    uint64_t started = ccubes_monotonic_nanoseconds();
    if (limit < 1 || limit > width) limit = width;
    FullChart c = {.budget.limits = {.memory_bytes = scratch, .work = FULL_GENERATION},
                   .rows = p->on_rows, .terms = original, .literals = before};
    NsatBudget *b = &c.budget;
    c.cubes = nsat_alloc(b, FULL_COLUMNS, sizeof(FullCube));
    if (!c.cubes) return before;
    if (!full_generate(&c, pi, width, limit)) {
        free(c.cubes);
        return before;
    }

    uint64_t generated = b->stats.work;
    size_t available = nsat_memory_available(b);
    if (!available) {
        free(c.cubes);
        return before;
    }
    uint64_t smaller = full_search(&c, FULL_SEARCH, available);
    int *candidate = NULL;
    if (c.terms < original || c.literals < before) {
        candidate = calloc((size_t)c.terms * width, sizeof(int));
        if (candidate) {
            for (int j = 0; j < c.terms; ++j) {
                const FullCube *cube = &c.cubes[c.selected[j]];
                for (unsigned m = cube->support; m; m &= m - 1) {
                    int i = __builtin_ctz(m);
                    candidate[i * c.terms + j] = 1 + ((cube->value >> i) & 1);
                }
            }
        }
    }
    free(c.cubes);
    int after = candidate ? fast_accept(pi, p, candidate, c.terms, before, scratch) : before;
    fprintf(stderr, "CCUBES_IPC_FULL_CHART columns=%d cover=%d->%d literals=%d->%d "
                    "generation=%llu smaller=%llu shorter=%llu limited=%d seconds=%.6f\n",
            c.count, original, pi->solmin, before, after, (unsigned long long)generated,
            (unsigned long long)smaller, (unsigned long long)b->stats.work, (int)c.limited,
            (ccubes_monotonic_nanoseconds() - started) / 1e9);
    return after;
}
