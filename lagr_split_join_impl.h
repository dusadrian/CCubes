/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#ifndef LAGR_SPLIT_JOIN_IMPL_H
#define LAGR_SPLIT_JOIN_IMPL_H

/* Private to the unit-cost native repair solver. A completed join minimizes
 * cardinality in the target core. Literal costs break witness ties;
 * the cardinality-only fixing and dominance rules do not certify literal cost. */
enum { R8_CORE = 1024, R8_COLS = 32, R8_ROWS = 63, R8_LIST_BUDGET = 262144 };

typedef struct {
    uint64_t bits[R8_CORE / 64];
    int count;
} R8Set;

static bool r8_expired(uint64_t deadline) {
    return deadline && lagr_monotonic_nanoseconds() >= deadline;
}

static void r8_insert(R8Set *s, int i) {
    s->bits[i / 64] |= UINT64_C(1) << (i % 64);
    ++s->count;
}

/* Remove both directions of each incidence. Empty vertices are inactive. */
static void r8_remove(R8Set *side, int i, R8Set *opposite, int words) {
    for (int w = 0; w < words; ++w) {
        uint64_t bits = side[i].bits[w];
        for (; bits; bits &= bits - 1) {
            R8Set *s = &opposite[64 * w + __builtin_ctzll(bits)];
            s->bits[i / 64] &= ~(UINT64_C(1) << (i % 64));
            --s->count;
        }
        side[i].bits[w] = 0;
    }
    side[i].count = 0;
}

static int r8_pivot(const R8Set *s, const R8Set *opposite, int words) {
    int best = -1;
    for (int w = 0; w < words; ++w) {
        for (uint64_t bits = s->bits[w]; bits; bits &= bits - 1) {
            int j = w * 64 + __builtin_ctzll(bits);
            if (best < 0 || opposite[j].count < opposite[best].count) {
                best = j;
            }
        }
    }
    return best;
}

static bool r8_subset(const R8Set *a, const R8Set *b, int words) {
    for (int w = 0; w < words; ++w) {
        if (a->bits[w] & ~b->bits[w]) {
            return false;
        }
    }
    return true;
}

/* Larger column coverage dominates smaller coverage. The implication runs
 * in the other direction for rows: satisfying fewer options is stronger. */
static bool r8_dominance(R8Set *side, int n, R8Set *opposite, int m, const int *cost) {
    const bool columns = cost != NULL;
    int words = (m + 63) / 64;
    bool changed = false;
    for (int i = 0; i < n; ++i) {
        if (!side[i].count) {
            continue;
        }
        int pivot = r8_pivot(&side[i], opposite, words);
        for (int w = 0; w < (n + 63) / 64 && side[i].count; ++w) {
            uint64_t bits = opposite[pivot].bits[w];
            while (bits && side[i].count) {
                int j = 64 * w + __builtin_ctzll(bits);
                bits &= bits - 1;
                if (i == j || side[j].count < side[i].count) {
                    continue;
                }
                if (side[i].count == side[j].count) {
                    /* Interchangeable columns keep the cheaper pattern. */
                    if (columns && cost[i] != cost[j]) {
                        if (cost[i] < cost[j]) {
                            continue;
                        }
                    } else if (columns ? i < j : i > j) {
                        continue;
                    }
                }
                if (r8_subset(&side[i], &side[j], words)) {
                    r8_remove(side, columns ? i : j, opposite, words);
                    changed = true;
                }
            }
        }
    }
    return changed;
}

static void r8_take(int j, R8Set *col, int n, R8Set *row, int m) {
    for (int w = 0; w < (n + 63) / 64; ++w) {
        for (uint64_t bits = col[j].bits[w]; bits; bits &= bits - 1) {
            r8_remove(row, w * 64 + __builtin_ctzll(bits), col, (m + 63) / 64);
        }
    }
}

typedef struct {
    uint64_t covered;
    int64_t literals;
    unsigned chosen;
    int count;
} R8Entry;

static int r8_cost_order(const void *left, const void *right) {
    const R8Entry *a = left, *b = right;
    if (a->count != b->count) {
        return a->count - b->count;
    }
    if (a->literals != b->literals) {
        return a->literals < b->literals ? -1 : 1;
    }
    return (a->chosen > b->chosen) - (a->chosen < b->chosen);
}

static int r8_mask_order(const void *left, const void *right) {
    const R8Entry *a = left, *b = right;
    if (a->covered != b->covered) {
        return a->covered < b->covered ? -1 : 1;
    }
    return r8_cost_order(a, b);
}

static R8Entry *r8_half(const uint64_t *mask, const int *cost, int n, int *size) {
    int length = 1 << n;
    R8Entry *list = malloc((size_t)length * sizeof(*list));
    if (!list) {
        return NULL;
    }
    list[0] = (R8Entry){0};
    for (unsigned s = 1; s < (unsigned)length; ++s) {
        int bit = __builtin_ctz(s);
        R8Entry prev = list[s & (s - 1)];
        list[s] = (R8Entry){prev.covered | mask[bit], prev.literals + cost[bit], s, prev.count + 1};
    }
    qsort(list, length, sizeof(*list), r8_mask_order);
    int used = 1;
    for (int i = 1; i < length; ++i) {
        if (list[i].covered != list[used - 1].covered) {
            list[used++] = list[i];
        }
    }
    *size = used;
    return list;
}

static bool r8_join(const uint64_t *mask, const int *cost, int n, int m, uint64_t deadline,
                    unsigned *chosen) {
    int mid = m / 2, nl = 0, nr = 0;
    R8Entry *left = r8_half(mask, cost, mid, &nl);
    R8Entry *right = r8_half(mask + mid, cost + mid, m - mid, &nr);
    int words = (nr + 63) / 64;
    uint64_t *index = calloc((size_t)n * words, sizeof(*index));
    bool complete = left && right && index && !r8_expired(deadline);
    int best = m + 1;
    int64_t best_literals = INT64_MAX;
    if (complete) {
        qsort(right, nr, sizeof(*right), r8_cost_order);
        for (int j = 0; j < nr; ++j) {
            for (uint64_t v = right[j].covered; v; v &= v - 1) {
                index[(size_t)__builtin_ctzll(v) * words + j / 64] |= UINT64_C(1) << (j % 64);
            }
        }
        uint64_t goal = (UINT64_C(1) << n) - 1;
        for (int i = 0; i < nl; ++i) {
            if ((i % 16) == 0 && r8_expired(deadline)) {
                complete = false;
                break;
            }
            for (int w = 0; w < words && left[i].count + right[w * 64].count <= best; ++w) {
                uint64_t hits = UINT64_MAX;
                for (uint64_t v = goal & ~left[i].covered; hits && v; v &= v - 1) {
                    hits &= index[(size_t)__builtin_ctzll(v) * words + w];
                }
                if (!hits) {
                    continue;
                }
                int j = w * 64 + __builtin_ctzll(hits);
                int terms = left[i].count + right[j].count;
                int64_t literals = left[i].literals + right[j].literals;
                if (terms < best || (terms == best && literals < best_literals)) {
                    best = terms;
                    best_literals = literals;
                    *chosen = left[i].chosen | (right[j].chosen << mid);
                }
                break; /* right is ordered by cardinality, then literals */
            }
        }
    }
    free(index);
    free(right);
    free(left);
    return complete && best <= m;
}

static int r8_root(int *parent, int i) {
    while (parent[i] != i) {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    return i;
}

/* Return a reconstructed witness only after every component finishes. */
static int r8_solve_core(int n, int m, R8Set *row, R8Set *col, const int *ids,
                         const bool *mandatory, const int *literals, uint64_t deadline, int *out) {
    int count = 0, cw = (m + 63) / 64;
    int cost_by_column[R8_CORE];
    for (int j = 0; j < m; ++j) {
        cost_by_column[j] = literals[ids[j]];
    }
    for (int r = 0; r < n; ++r) {
        if (!row[r].count) {
            return -1;
        }
    }
    for (int j = 0; j < m; ++j) {
        if (mandatory[j]) {
            out[count++] = ids[j];
            r8_take(j, col, n, row, m);
        }
    }
    for (;;) {
        if (r8_expired(deadline)) {
            return -1;
        }
        if (r8_dominance(col, m, row, n, cost_by_column)) {
            continue;
        }
        bool changed = false;
        for (int r = 0; r < n; ++r) {
            if (row[r].count == 1) {
                int j = r8_pivot(&row[r], col, cw);
                out[count++] = ids[j];
                r8_take(j, col, n, row, m);
                changed = true;
            }
        }
        if (!changed && !r8_dominance(row, n, col, m, NULL)) {
            break;
        }
    }
    int parent[R8_CORE];
    for (int j = 0; j < m; ++j) {
        parent[j] = j;
    }
    for (int r = 0; r < n; ++r) {
        if (row[r].count) {
            int pivot = r8_pivot(&row[r], col, cw);
            for (int w = 0; w < cw; ++w) {
                for (uint64_t v = row[r].bits[w]; v; v &= v - 1) {
                    int a = r8_root(parent, w * 64 + __builtin_ctzll(v));
                    parent[a] = r8_root(parent, pivot);
                }
            }
        }
    }
    int row_group[R8_CORE];
    for (int r = 0; r < n; ++r) {
        row_group[r] = row[r].count ? r8_root(parent, r8_pivot(&row[r], col, cw)) : -1;
    }
    unsigned budget = R8_LIST_BUDGET;
    for (int g = 0; g < m; ++g) {
        if (col[g].count && parent[g] == g) {
            int local_cols[R8_COLS], local_rows[R8_ROWS], nc = 0, nr = 0;
            for (int j = 0; j < m; ++j) {
                if (col[j].count && r8_root(parent, j) == g) {
                    if (nc == R8_COLS) {
                        return -1;
                    }
                    local_cols[nc++] = j;
                }
            }
            for (int r = 0; r < n; ++r) {
                if (row_group[r] == g) {
                    if (nr == R8_ROWS) {
                        return -1;
                    }
                    local_rows[nr++] = r;
                }
            }
            unsigned entries = (1U << (nc / 2)) + (1U << (nc - nc / 2));
            if (entries > budget || r8_expired(deadline)) {
                return -1;
            }
            budget -= entries;
            uint64_t mask[R8_COLS] = {0};
            int cost[R8_COLS];
            for (int j = 0; j < nc; ++j) {
                const R8Set *s = &col[local_cols[j]];
                cost[j] = literals[ids[local_cols[j]]];
                for (int i = 0; i < nr; ++i) {
                    int r = local_rows[i];
                    if (s->bits[r / 64] & (UINT64_C(1) << (r % 64))) {
                        mask[j] |= UINT64_C(1) << i;
                    }
                }
            }
            unsigned chosen = 0;
            if (!r8_join(mask, cost, nr, nc, deadline, &chosen)) {
                return -1;
            }
            for (; chosen; chosen &= chosen - 1) {
                out[count++] = ids[local_cols[__builtin_ctz(chosen)]];
            }
        }
    }
    return count;
}

static int r8_target_cover(int rows, int cols, int **rc, const int *rn, const LagrRootBound *proof,
                           int target, const int *literals, uint64_t deadline, int *out) {
    if (rows > R8_CORE || !proof->valid || r8_expired(deadline)) {
        return -1;
    }
    int ids[R8_CORE], m = 0;
    bool mandatory[R8_CORE];
    for (int j = 0; j < cols; ++j) {
        if (rn[j] > 0 && !lagr_root_excludes(proof, j, target)) {
            if (m == R8_CORE) {
                return -1;
            }
            ids[m] = j;
            mandatory[m++] = lagr_root_requires(proof, j, target);
        }
    }
    if (!m) {
        return -1;
    }
    R8Set *row = calloc(rows, sizeof(*row)), *col = calloc(m, sizeof(*col));
    int found = -1;
    if (row && col) {
        for (int j = 0; j < m; ++j) {
            for (int i = 0; i < rn[ids[j]]; ++i) {
                int r = rc[ids[j]][i];
                r8_insert(&row[r], j);
                r8_insert(&col[j], r);
            }
        }
        found = r8_solve_core(rows, m, row, col, ids, mandatory, literals, deadline, out);
    }
    free(row);
    free(col);
    return found;
}
#endif
