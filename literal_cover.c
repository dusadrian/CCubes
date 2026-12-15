/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */

#include "literal_cover.h"
#include "native_sat_support.h"

typedef struct {
    int column, cost, gain;
} Column;

typedef struct {
    const PIChartView *chart;
    const int *cost;
    Column *order;
    size_t *offset;
    int *columns, *blocked, *best;
    int path[LITERAL_COVER_MAX_TERMS], k;
    uint64_t *masks;
    LiteralCoverResult result;
    NsatBudget budget;
} Search;

static int compare_columns(const void *a, const void *b) {
    const Column *x = a, *y = b;
    if (x->cost != y->cost) return x->cost - y->cost;
    if (x->gain != y->gain) return y->gain - x->gain;
    return x->column - y->column;
}

/* A fixed-size incumbent need not be minimum-cardinality. Complete an early
 * cover with the cheapest unused columns still allowed by this branch. */
static void finish(Search *s, int depth, uint64_t cost) {
    for (int i = 0; depth < s->k; ++i) {
        if (i == s->chart->cols || !nsat_work(&s->budget, 1)) return;
        int c = s->order[i].column;
        if (s->blocked[c]) continue;
        s->path[depth++] = c;
        cost += s->cost[c];
    }
    if (cost < s->result.literals) {
        memcpy(s->best, s->path, (size_t)s->k * sizeof(int));
        s->result.literals = cost;
    }
}

/* Sorted columns have nondecreasing cost. A column covered by an earlier
 * one is unnecessary for branching. Replace it by the earlier column or,
 * if both were selected, let finish() fill the spare slot. Keep the full
 * order for this padding, including every dominated column. */
static void filter_dominated(Search *s) {
    const PIChartView *chart = s->chart;
    const int n = chart->cols;
    const uint64_t pairs = (uint64_t)n * (n - 1) / 2;
    const uint64_t left = s->budget.limits.work - s->budget.stats.work;
    if (pairs > left / chart->words) return;
    const uint64_t work = pairs * chart->words + s->offset[chart->rows] + chart->rows;
    if (work > left / 8 || !nsat_work(&s->budget, work)) return;

    bool changed = false;
    for (int i = 1; i < n; ++i) {
        const int c = s->order[i].column;
        const uint64_t *bits = chart->bits + (size_t)c * chart->words;
        for (int j = 0; j < i; ++j) {
            if (s->order[j].gain < s->order[i].gain) continue;
            const int earlier = s->order[j].column;
            const uint64_t *other = chart->bits + (size_t)earlier * chart->words;
            int w = 0;
            while (w < chart->words && !(bits[w] & s->masks[w] & ~other[w])) ++w;
            if (w == chart->words) {
                s->blocked[c] = 1;
                changed = true;
                break;
            }
        }
    }
    if (!changed) return;
    size_t out = 0;
    for (int r = 0; r < chart->rows; ++r) {
        size_t start = s->offset[r];
        s->offset[r] = out;
        for (size_t i = start; i < s->offset[r + 1]; ++i) {
            int c = s->columns[i];
            if (!s->blocked[c]) s->columns[out++] = c;
        }
    }
    s->offset[chart->rows] = out;
    memset(s->blocked, 0, (size_t)n * sizeof(int));
}

static void search(Search *s, int depth, uint64_t cost) {
    const PIChartView *chart = s->chart;
    const int words = chart->words, slots = s->k - depth;
    const uint64_t cheapest = s->order[0].cost;
    uint64_t bound = cost + slots * cheapest;
    if (bound >= s->result.literals || !nsat_work(&s->budget, words)) return;
    ++s->result.nodes;
    const uint64_t *open = s->masks + (size_t)depth * words;
    uint64_t *next = s->masks + (size_t)(depth + 1) * words;
    memcpy(next, open, (size_t)words * sizeof(*open));

    /* Each packed row needs a separate column. Remove all rows reachable
     * from it in one available column before charging the next minimum. */
    int pivot = -1, degree = INT_MAX, packed = 0;
    for (int w = 0; w < words; ++w) {
        while (next[w]) {
            if (++packed > slots) return;
            int r = w * chart->cov_bits + __builtin_ctzll(next[w]);
            int choices = 0;
            for (size_t i = s->offset[r]; i < s->offset[r + 1]; ++i) {
                if (!nsat_work(&s->budget, 1)) return;
                int c = s->columns[i];
                if (s->blocked[c]) continue;
                if (!choices++) {
                    bound += s->cost[c] - cheapest;
                    if (bound >= s->result.literals) return;
                }
                if (!nsat_work(&s->budget, words - w)) return;
                const uint64_t *bits = chart->bits + (size_t)c * words;
                for (int j = w; j < words; ++j) next[j] &= ~bits[j];
            }
            if (!choices) return;
            if (choices < degree) {
                degree = choices;
                pivot = r;
            }
        }
    }
    if (pivot < 0) {
        finish(s, depth, cost);
        return;
    }

    /* Partition by the first chosen column covering this pivot. Earlier
     * siblings stay excluded until we return to the parent. */
    size_t start = s->offset[pivot], i = start;
    for (; i < s->offset[pivot + 1]; ++i) {
        int c = s->columns[i];
        if (s->blocked[c]) continue;
        if (cost + s->cost[c] + (slots - 1) * cheapest >= s->result.literals) break;
        if (!nsat_work(&s->budget, words)) return;
        const uint64_t *bits = chart->bits + (size_t)c * words;
        for (int w = 0; w < words; ++w) next[w] = open[w] & ~bits[w];
        s->path[depth] = c;
        s->blocked[c] = depth + 1;
        search(s, depth + 1, cost + s->cost[c]);
        if (s->budget.status != NSAT_OK) return;
    }
    for (size_t j = start; j < i; ++j) {
        int c = s->columns[j];
        if (s->blocked[c] == depth + 1) s->blocked[c] = 0;
    }
}

static LiteralCoverResult solve(const PIChartView *chart, const int *cost,
                                int k, uint64_t incumbent, int *selected,
                                uint64_t work, size_t memory, int *minimum) {
    Search s = {.chart = chart, .cost = cost, .k = k, .best = selected,
                .result.literals = incumbent,
                .budget.limits = {.work = work, .memory_bytes = memory}};
    if (!chart || !chart->bits || !cost || !selected || k < 1 || k > LITERAL_COVER_MAX_TERMS ||
        chart->cols < 1 || (!minimum && k > chart->cols) || chart->rows < 1 ||
        chart->cov_bits < 1 || chart->cov_bits > 64 ||
        chart->words != 1 + (chart->rows - 1) / chart->cov_bits || !work || !memory)
        return s.result;
    const int cols = chart->cols, rows = chart->rows, words = chart->words;
    NsatBudget *b = &s.budget;
    /* Charge both column scans and an estimate for sorting the columns. */
    unsigned levels = 0;
    for (int n = cols; n; n >>= 1) ++levels;
    if ((size_t)cols > SIZE_MAX / (size_t)rows ||
        !nsat_work(b, (uint64_t)cols * (2ULL * words + levels) + rows)) return s.result;
    s.order = nsat_alloc(b, cols, sizeof(Column));
    s.blocked = nsat_alloc(b, cols, sizeof(int));
    s.offset = nsat_alloc(b, (size_t)rows + 1, sizeof(size_t));
    s.masks = nsat_alloc(b, words, (k + 2) * sizeof(uint64_t));
    if (!s.order || !s.blocked || !s.offset || !s.masks) goto done;
    memset(s.blocked, 0, (size_t)cols * sizeof(int));
    memset(s.offset, 0, ((size_t)rows + 1) * sizeof(size_t));
    for (int w = 0; w < words; ++w) {
        int n = w + 1 == words ? rows - w * chart->cov_bits : chart->cov_bits;
        s.masks[w] = UINT64_MAX >> (64 - n);
    }
    for (int c = 0; c < cols; ++c) {
        if (cost[c] < 0) goto done;
        s.order[c] = (Column){c, cost[c], 0};
        for (int w = 0; w < words; ++w) {
            uint64_t bits = chart->bits[(size_t)c * words + w] & s.masks[w];
            int gain = __builtin_popcountll(bits);
            if (!nsat_work(b, 2 * gain)) goto done;
            s.order[c].gain += gain;
            for (; bits; bits &= bits - 1)
                ++s.offset[w * chart->cov_bits + __builtin_ctzll(bits)];
        }
    }
    for (int r = 0; r < rows; ++r) {
        if (!s.offset[r]) {
            s.result.complete = true;
            goto done;
        }
        if (r) s.offset[r] += s.offset[r - 1];
    }
    s.offset[rows] = s.offset[rows - 1];
    s.columns = nsat_alloc(b, s.offset[rows], sizeof(int));
    if (!s.columns) goto done;
    qsort(s.order, cols, sizeof(Column), compare_columns);
    /* Fill backwards so each row sees cheap columns first. */
    for (int i = cols; i-- > 0;) {
        int c = s.order[i].column;
        for (int w = 0; w < words; ++w) {
            uint64_t bits = chart->bits[(size_t)c * words + w] & s.masks[w];
            for (; bits; bits &= bits - 1) {
                int r = w * chart->cov_bits + __builtin_ctzll(bits);
                s.columns[--s.offset[r]] = c;
            }
        }
    }
    filter_dominated(&s);
    /* Reuse the sorted incidence lists and the same work allowance for
     * successively larger targets. At a smaller size even a more expensive
     * cover wins. Stop at the first feasible size, including a witness found
     * before a work limit. Exhausted branches restore all exclusions. */
    for (s.k = minimum ? 1 : k; s.k <= k && s.k <= cols; ++s.k) {
        s.result.literals = s.k < k ? UINT64_MAX : incumbent;
        search(&s, 0, 0);
        if (s.k == k) break;
        if (s.result.literals != UINT64_MAX) {
            *minimum = s.k;
            break;
        }
        s.result.literals = incumbent;
        if (b->status != NSAT_OK) break;
    }
    s.result.complete = b->status == NSAT_OK;
done:
    s.result.work = b->stats.work;
    free(s.columns);
    free(s.masks);
    free(s.offset);
    free(s.blocked);
    free(s.order);
    return s.result;
}

LiteralCoverResult literal_cover_search(const PIChartView *chart, const int *cost,
                                        int k, uint64_t incumbent, int *selected,
                                        uint64_t work, size_t memory) {
    return solve(chart, cost, k, incumbent, selected, work, memory, NULL);
}

LiteralCoverResult literal_cover_minimize(const PIChartView *chart, const int *cost,
                                          int *k, uint64_t incumbent, int *selected,
                                          uint64_t work, size_t memory) {
    return solve(chart, cost, k ? *k : 0, incumbent, selected, work, memory, k);
}
