/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */

/* For a large point cover, try to release one product by reassigning
 * points covered only by it. The native pool stays read-only. A local
 * chart always includes the points that lose their last shared owner. */
enum {
    LARGE_TERMS = 1024, LARGE_WIDTH = 128, LARGE_ROWS = 32768,
    LARGE_GROUP = 28, LARGE_LEVELS = 6, LARGE_CHOICES = 6,
    LARGE_EXTRA = 128, LARGE_TRIALS = 96, LARGE_HISTORY = 2048,
    LARGE_PASSES = 48, LARGE_IDLE = 6,
    LARGE_SETUP = 2000000000, LARGE_SEARCH = 268435456,
    LARGE_REPEAT_SEARCH = 1600000000,
    LARGE_TRIAL_WORK = 20000000
};

#define LARGE_REPEAT_SETUP UINT64_C(19000000000)

typedef struct {
    int row, level, count, to[LARGE_CHOICES];
} LargePoint;

typedef struct {
    uint64_t mask[2], value[2];
} LargeCore;

typedef struct {
    const WeightedMMCSPreparedRows *p;
    const int *patterns;
    const uint64_t *pool;
    int cols, k, limit;
    int *incumbent, *extra, *cost;
    uint64_t *masks, *added;
    LargePoint *points;
    int *start, *level, *destination;
    LargeCore *core;
    FullCube *candidates, *kept;
    NsatBudget budget;
    uint64_t search;
    uint32_t rng;
    int group[LARGE_GROUP], size, generated, trials, limited, anchors;
    int *best, terms, literals;
    int *slots, saved, capacity, pass, reused;
} LargeSearch;

static uint32_t large_draw(LargeSearch *s) {
    uint32_t x = s->rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return s->rng = x;
}

static void large_add_row(LargeCore *a, const WeightedMMCSPreparedRows *p, int row) {
    const uint64_t *v = p->on_bits + (size_t)row * p->row_words;
    for (int w = 0; w < p->row_words; ++w) a->mask[w] &= ~(a->value[w] ^ v[w]);
}

/* The most specific cube containing a set of points fixes exactly the
 * inputs they share. If it hits an OFF point, no cube can take this set. */
static uint64_t large_off_word(const WeightedMMCSPreparedRows *p, int i, int sign, int w) {
    uint64_t bits = p->off_columns[i * p->off_column_words + w];
    return sign ? bits : ~bits;
}

static bool large_legal(LargeSearch *s, const LargeCore *a) {
    const WeightedMMCSPreparedRows *p = s->p;
    int work = 0;
    for (int w = 0; w < p->off_column_words; ++w) {
        uint64_t off = fast_full_word(p->off_rows, w);
        ++work;
        for (int j = 0; j < p->row_words && off; ++j) {
            for (uint64_t m = a->mask[j]; m && off; m &= m - 1) {
                int bit = __builtin_ctzll(m);
                off &= large_off_word(p, 64 * j + bit, (a->value[j] >> bit) & 1, w);
                ++work;
            }
        }
        if (off) {
            nsat_work(&s->budget, work);
            return false;
        }
    }
    return nsat_work(&s->budget, work);
}

/* Extra patterns follow the active cover in the shared cost array. */
static void large_resize(LargeSearch *s, int terms) {
    if (s->k == terms) return;
    int *cost = s->cost + s->cols + LARGE_EXTRA;
    memmove(cost + terms, cost + s->k, s->saved * sizeof(int));
    s->k = terms;
}

static bool large_private(LargeSearch *s) {
    const WeightedMMCSPreparedRows *p = s->p;
    int width = p->ninputs, words = p->on_column_words;
    /* Drop redundant products one by one. Two products may share
     * their last point, so test against current multiplicities. */
    int *owners = s->destination;
    memset(owners, 0, p->on_rows * sizeof(int));
    for (int j = 0; j < s->k; ++j) {
        uint64_t *m = s->masks + j * words;
        if (!progressive_pattern_coverage_prepared(p, s->incumbent + j * width, m)) return false;
        for (int w = 0; w < words; ++w)
            for (uint64_t b = m[w]; b; b &= b - 1) ++owners[64 * w + __builtin_ctzll(b)];
    }
    int kept = 0;
    for (int j = 0; j < s->k; ++j) {
        uint64_t *m = s->masks + j * words;
        bool needed = false;
        for (int w = 0; w < words && !needed; ++w)
            for (uint64_t b = m[w]; b; b &= b - 1)
                if (owners[64 * w + __builtin_ctzll(b)] == 1) { needed = true; break; }
        if (!needed) {
            for (int w = 0; w < words; ++w)
                for (uint64_t b = m[w]; b; b &= b - 1) --owners[64 * w + __builtin_ctzll(b)];
            s->literals -= s->cost[s->cols + j];
            continue;
        }
        if (kept != j) {
            memcpy(s->masks + kept * words, m, words * sizeof(uint64_t));
            memcpy(s->incumbent + kept * width, s->incumbent + j * width, width * sizeof(int));
            s->cost[s->cols + kept] = s->cost[s->cols + j];
        }
        ++kept;
    }
    if (kept < s->k) {
        large_resize(s, kept);
        s->terms = kept;
        for (int j = 0; j < kept; ++j)
            for (int i = 0; i < width; ++i) s->best[i * kept + j] = s->incumbent[j * width + i];
    }
    int n = 0;
    for (int j = 0; j < s->k; ++j) {
        s->start[j] = n;
        for (int w = 0; w < words; ++w) {
            for (uint64_t m = s->masks[j * words + w]; m; m &= m - 1) {
                int r = 64 * w + __builtin_ctzll(m);
                if (owners[r] == 1)
                    s->points[n++] = (LargePoint){.row = r, .level = LARGE_LEVELS};
            }
        }
    }
    s->start[s->k] = n;
    return n > 0;
}

/* In each layer, keep the points with no possible recipient in earlier
 * layers. Build all receiver cores before testing any more transfers.
 * These dependencies suggest groups only. The chart decides feasibility. */
static bool large_transfers(LargeSearch *s) {
    const WeightedMMCSPreparedRows *p = s->p;
    /* Alternate shorter and deeper chains. An empty receiver need
     * not stop other chains on the later passes. */
    static const int depths[] = {3, 4, LARGE_LEVELS};
    int depth = depths[s->pass % 3];
    for (int level = 0; level < depth; ++level) {
        for (int j = 0; j < s->k; ++j) {
            LargeCore *a = &s->core[level * s->k + j];
            *a = (LargeCore){0};
            int first = -1;
            for (int i = s->start[j]; i < s->start[j + 1]; ++i) {
                LargePoint *v = &s->points[i];
                if (v->level < level) continue;
                if (first < 0) {
                    first = v->row;
                    for (int w = 0; w < p->row_words; ++w) {
                        a->mask[w] = fast_full_word(p->ninputs, w);
                        a->value[w] = p->on_bits[first * p->row_words + w];
                    }
                } else large_add_row(a, p, v->row);
            }
            if (first < 0 && !s->pass) return true;
        }
        bool changed = false;
        for (int h = 0; h < s->k; ++h) {
            const LargeCore *core = &s->core[level * s->k + h];
            if (!(core->mask[0] | core->mask[1])) continue;
            /* Every unassigned point already failed with the previous
             * core. Retry only receivers that gained a common literal. */
            if (level && !memcmp(core->mask, (core - s->k)->mask, sizeof(core->mask))) continue;
            if (!nsat_work(&s->budget, p->off_rows + p->on_rows)) return false;
            /* If only one common literal separates an OFF point, a
             * proposed transfer must keep that literal. */
            uint64_t required[2] = {0};
            for (int r = 0; r < p->off_rows; ++r) {
                const uint64_t *off = p->off_bits + r * p->row_words;
                uint64_t lo = core->mask[0] & (core->value[0] ^ off[0]);
                uint64_t hi = p->row_words == 2 ? core->mask[1] & (core->value[1] ^ off[1]) : 0;
                if (!hi && !(lo & (lo - 1))) required[0] |= lo;
                if (!lo && !(hi & (hi - 1))) required[1] |= hi;
            }
            for (int j = 0; j < s->k; ++j) {
                if (j == h) continue;
                for (int i = s->start[j]; i < s->start[j + 1]; ++i) {
                    LargePoint *v = &s->points[i];
                    if (v->level < level || v->count == LARGE_CHOICES) continue;
                    LargeCore a = *core;
                    large_add_row(&a, p, v->row);
                    if ((required[0] & ~a.mask[0]) || (required[1] & ~a.mask[1])) continue;
                    if (large_legal(s, &a)) {
                        changed = true;
                        v->level = level;
                        v->to[v->count++] = h;
                    }
                    if (s->budget.status != NSAT_OK) return false;
                }
            }
        }
        if (!changed) break;
    }
    return true;
}

/* Include receivers recursively. A receiver at level d may need to
 * release its own points from levels below d before it can accept one. */
static bool large_group(LargeSearch *s, int root) {
    int done[LARGE_TERMS] = {0};
    for (int j = 0; j < s->k; ++j) s->level[j] = -1;
    s->size = 1;
    s->group[0] = root;
    s->level[root] = LARGE_LEVELS;
    for (;;) {
        int j = -1;
        for (int g = s->size - 1; g >= 0; --g) {
            int h = s->group[g];
            if (done[h] < s->level[h]) { j = h; break; }
        }
        if (j < 0) return s->size > 1;
        for (int i = s->start[j]; i < s->start[j + 1]; ++i) {
            const LargePoint *v = &s->points[i];
            if (v->level >= s->level[j] || v->level < done[j]) continue;
            int h = v->to[large_draw(s) % v->count];
            if (s->level[h] < 0) {
                if (s->size == LARGE_GROUP) return false;
                s->group[s->size++] = h;
            }
            s->destination[i] = h;
            if (s->level[h] < v->level) s->level[h] = v->level;
        }
        done[j] = s->level[j];
    }
}

/* Starting from common literals, greedily exclude OFF points. Try a
 * different tie order for each proposal, then drop redundant literals. */
static void large_generate(LargeSearch *s, LargeCore a) {
    const WeightedMMCSPreparedRows *p = s->p;
    if (s->generated == LARGE_EXTRA || s->budget.status != NSAT_OK || !large_legal(s, &a)) return;
    int width = p->ninputs, words = p->off_column_words;
    uint64_t off[LARGE_ROWS / 64];
    for (int w = 0; w < words; ++w) off[w] = fast_full_word(p->off_rows, w);
    int *pattern = s->extra + s->generated * width;
    memset(pattern, 0, width * sizeof(int));
    int order[LARGE_WIDTH], cost = 0, remaining = p->off_rows;
    while (remaining) {
        int best = -1, least = remaining, ties = 0;
        for (int j = 0; j < p->row_words; ++j) {
            for (uint64_t m = a.mask[j]; m; m &= m - 1) {
                int bit = __builtin_ctzll(m), i = 64 * j + bit, count = 0;
                int sign = (a.value[j] >> bit) & 1;
                if (!nsat_work(&s->budget, words)) return;
                for (int w = 0; w < words; ++w)
                    count += __builtin_popcountll(off[w] & large_off_word(p, i, sign, w));
                if (count < least) {
                    best = i;
                    least = count;
                    ties = 1;
                } else if (count == least && best >= 0 && large_draw(s) % ++ties == 0) best = i;
            }
        }
        if (best < 0) return;
        int sign = (a.value[best / 64] >> (best % 64)) & 1;
        pattern[best] = sign + 1;
        order[cost++] = best;
        a.mask[best / 64] &= ~(UINT64_C(1) << (best % 64));
        for (int w = 0; w < words; ++w) off[w] &= large_off_word(p, best, sign, w);
        remaining = least;
    }
    a.mask[0] = a.mask[1] = 0;
    for (int h = 0; h < cost; ++h) a.mask[order[h] / 64] |= UINT64_C(1) << (order[h] % 64);
    int n = cost;
    for (int h = 0; h < cost; ++h) {
        int i = order[h];
        uint64_t bit = UINT64_C(1) << (i % 64);
        a.mask[i / 64] ^= bit;
        if (large_legal(s, &a)) { pattern[i] = 0; --n; }
        else a.mask[i / 64] |= bit;
    }
    if (n > s->limit || !nsat_work(&s->budget, n * (words + p->on_column_words))) return;
    uint64_t *mask = s->added + s->generated * p->on_column_words;
    if (progressive_pattern_coverage_prepared(p, pattern, mask))
        s->cost[s->cols + s->k + s->generated++] = n;
}

static void large_transferred_cubes(LargeSearch *s, const uint64_t *open) {
    s->generated = 0;
    for (int g = 1; g < s->size && s->budget.status == NSAT_OK; ++g) {
        int h = s->group[g], level = s->level[h];
        LargeCore base = s->core[level * s->k + h], all = base;
        int count = 0;
        for (int a = 0; a < s->size; ++a) {
            int j = s->group[a];
            for (int i = s->start[j]; i < s->start[j + 1]; ++i) {
                if (s->points[i].level >= s->level[j] || s->destination[i] != h) continue;
                LargeCore one = base;
                large_add_row(&one, s->p, s->points[i].row);
                large_generate(s, one);
                large_add_row(&all, s->p, s->points[i].row);
                ++count;
            }
        }
        if (count > 1) large_generate(s, all);
        /* Some points were shared only inside the released group.
         * Try keeping as many of those obligations as possible too. */
        if (s->pass && count && s->budget.status == NSAT_OK && large_legal(s, &all)) {
            int words = s->p->on_column_words;
            LargeCore keep = all;
            for (int w = 0; w < words; ++w) {
                for (uint64_t m = open[w] & s->masks[h * words + w]; m; m &= m - 1) {
                    LargeCore next = keep;
                    large_add_row(&next, s->p, 64 * w + __builtin_ctzll(m));
                    if (memcmp(next.mask, keep.mask, sizeof(next.mask)) && large_legal(s, &next))
                        keep = next;
                }
            }
            if (memcmp(keep.mask, all.mask, sizeof(keep.mask))) large_generate(s, keep);
        }
    }
}

static int large_order(const void *left, const void *right) {
    const FullCube *a = left, *b = right;
    if (a->cost != b->cost) return a->cost - b->cost;
    if (a->value != b->value) return a->value < b->value ? 1 : -1;
    return (int)a->support - (int)b->support;
}

/* On this chart support indexes an original-width pattern and value is
 * the number of residual rows covered. No input projection is needed. */
static int large_project(LargeSearch *s, FullChart *chart) {
    int words = s->p->on_column_words, rows = 0, active = 0;
    uint64_t open[LARGE_ROWS / 64];
    int index[LARGE_ROWS / 64];
    unsigned char map[LARGE_ROWS];
    if (!nsat_work(&s->budget, s->k * words)) return 0;
    for (int w = 0; w < words; ++w) open[w] = fast_full_word(s->p->on_rows, w);
    for (int h = 0; h < s->k; ++h) {
        if (s->level[h] >= 0) continue;
        for (int w = 0; w < words; ++w) open[w] &= ~s->masks[h * words + w];
    }
    for (int w = 0; w < words; ++w) {
        if (open[w]) index[active++] = w;
        for (uint64_t m = open[w]; m; m &= m - 1) {
            if (rows == FULL_ROWS) return 0;
            map[64 * w + __builtin_ctzll(m)] = (unsigned char)rows++;
        }
    }
    if (!rows) return 0;
    chart->rows = rows;
    large_transferred_cubes(s, open);
    /* The temporary group occupies the first LARGE_EXTRA slots.
     * Later passes may also use the compact history that follows it. */
    int current = s->cols + s->k + s->generated;
    int count = 0, n = current + (s->pass ? s->saved : 0);
    if (!nsat_work(&s->budget, (uint64_t)n * (active + 1))) return 0;
    for (int a = 0; a < n; ++a) {
        int j = a < current ? a : a + LARGE_EXTRA - s->generated;
        int h = j - s->cols;
        if (h >= 0 && h < s->k && s->level[h] < 0) continue;
        const uint64_t *bits = h < 0 ? s->pool + j * words :
                               h < s->k ? s->masks + h * words : s->added + (h - s->k) * words;
        FullCube cube = {.support = (unsigned)j, .cost = s->cost[j]};
        for (int l = 0; l < active; ++l) {
            int w = index[l];
            for (uint64_t m = bits[w] & open[w]; m; m &= m - 1) {
                int r = map[w * 64 + __builtin_ctzll(m)];
                cube.points[r / 64] |= UINT64_C(1) << (r % 64);
                ++cube.value;
            }
        }
        if (cube.value && cube.cost <= s->limit) s->candidates[count++] = cube;
    }
    qsort(s->candidates, count, sizeof(FullCube), large_order);
    /* Only an earlier column covering our first point could dominate. */
    uint64_t by_row[FULL_ROWS][FULL_COLUMNS / 64] = {{0}};
    chart->cubes = s->kept;
    for (int i = 0; i < count && chart->count < FULL_COLUMNS; ++i) {
        FullCube *a = &s->candidates[i];
        int w = 0;
        while (!a->points[w]) ++w;
        int r = w * 64 + __builtin_ctzll(a->points[w]);
        bool dominated = false;
        for (int v = 0; v * 64 < chart->count && !dominated; ++v) {
            for (uint64_t m = by_row[r][v]; m; m &= m - 1) {
                FullCube *b = &s->kept[v * 64 + __builtin_ctzll(m)];
                int u = 0;
                while (u < FULL_WORDS && !(a->points[u] & ~b->points[u])) ++u;
                if (u == FULL_WORDS) { dominated = true; break; }
            }
        }
        if (dominated) continue;
        int id = chart->count++;
        s->kept[id] = *a;
        for (int u = 0; u < FULL_WORDS; ++u)
            for (uint64_t m = a->points[u]; m; m &= m - 1)
                by_row[u * 64 + __builtin_ctzll(m)][id / 64] |= UINT64_C(1) << (id % 64);
    }
    return chart->count;
}

static const int *large_pattern(const LargeSearch *s, int id) {
    int width = s->p->ninputs;
    if (id < s->cols) return s->patterns + id * width;
    id -= s->cols;
    if (id < s->k) return s->incumbent + id * width;
    return s->extra + (id - s->k) * width;
}

static void large_solve(LargeSearch *s, int before) {
    FullChart c = {.terms = s->size};
    if (!large_project(s, &c)) return;
    int released = 0;
    for (int i = 0; i < s->size; ++i) released += s->cost[s->cols + s->group[i]];
    c.literals = released;
    c.budget.limits.poll = s->budget.limits.poll;
    c.budget.limits.context = s->budget.limits.context;
    size_t bytes = nsat_memory_available(&s->budget);
    if (!bytes) return;
    uint64_t work = s->search < LARGE_TRIAL_WORK ? s->search : LARGE_TRIAL_WORK;
    uint64_t smaller = full_search(&c, work, bytes);
    s->search -= smaller + c.budget.stats.work;
    ++s->trials;
    s->limited += c.limited;
    int terms = s->k - s->size + c.terms, literals = before - released + c.literals;
    if (terms > s->terms || (terms == s->terms && literals >= s->literals)) return;
    int width = s->p->ninputs, pos = 0;
    for (int h = 0; h < s->k; ++h) {
        if (s->level[h] >= 0) continue;
        const int *pattern = s->incumbent + h * width;
        int row = terms == s->k ? h : pos++;
        for (int j = 0; j < width; ++j) s->best[j * terms + row] = pattern[j];
    }
    for (int i = 0; i < c.terms; ++i) {
        int id = (int)c.cubes[c.selected[i]].support;
        if (id >= s->cols + s->k + LARGE_EXTRA) ++s->reused;
        const int *pattern = large_pattern(s, id);
        int row = terms == s->k ? s->group[i] : pos++;
        for (int j = 0; j < width; ++j) s->best[j * terms + row] = pattern[j];
    }
    s->terms = terms;
    s->literals = literals;
}

/* Try each root on the same cover before accepting a literal saving.
 * Keep the group suggestions, but rebuild the masks for all replacements
 * so subsequent exchanges include every point that needs a new owner. */
static bool large_update(LargeSearch *s) {
    int width = s->p->ninputs, words = s->p->on_column_words;
    for (int j = 0; j < s->k; ++j) {
        int *pattern = s->incumbent + j * width;
        bool changed = false;
        int cost = 0;
        for (int i = 0; i < width; ++i) {
            int v = s->best[i * s->k + j];
            changed |= pattern[i] != v;
            pattern[i] = v;
            cost += v != 0;
        }
        s->cost[s->cols + j] = cost;
        if (changed && !progressive_pattern_coverage_prepared(s->p, pattern, s->masks + j * words))
            return false;
    }
    return true;
}

/* Keep a bounded sample of distinct alternatives in this invocation.
 * Patterns are already checked and masks are for exactly these rows. */
static void large_keep(LargeSearch *s, const int *pattern, const uint64_t *mask, int cost) {
    if (!s->capacity) return;
    /* On a hash collision the newer alternative replaces the old one. */
    int width = s->p->ninputs, words = s->p->on_column_words;
    uint32_t hash = 2166136261U;
    for (int i = 0; i < width; ++i) hash = (hash ^ pattern[i]) * 16777619U;
    int slot = hash % s->capacity;
    int j = s->slots[slot] - 1;
    if (j >= 0 && !memcmp(s->extra + j * width, pattern, width * sizeof(int))) return;
    if (j < 0) {
        j = LARGE_EXTRA + s->saved++;
        s->slots[slot] = j + 1;
    }
    memcpy(s->extra + j * width, pattern, width * sizeof(int));
    memcpy(s->added + j * words, mask, words * sizeof(uint64_t));
    s->cost[s->cols + s->k + j] = cost;
}

static void large_collect(LargeSearch *s) {
    for (int j = 0; j < s->generated; ++j)
        large_keep(s, s->extra + j * s->p->ninputs, s->added + j * s->p->on_column_words,
                   s->cost[s->cols + s->k + j]);
}

static void large_run(LargeSearch *s) {
    if (!large_private(s) || !large_transfers(s)) return;
    int before = s->literals;
    /* Visit products that could release every private point first.
     * A partial transfer can still save literals at fixed cardinality. */
    int roots[LARGE_TERMS], partial[LARGE_TERMS], others = 0;
    for (int j = 0; j < s->k; ++j) {
        int movable = 0;
        for (int i = s->start[j]; i < s->start[j + 1]; ++i)
            movable += s->points[i].count != 0;
        if (movable == s->start[j + 1] - s->start[j]) roots[s->anchors++] = j;
        else if (movable) partial[others++] = j;
    }
    /* Use a reproducible new order when trying deeper transfers. */
    if (s->pass) {
        for (int i = s->anchors - 1; i > 0; --i) {
            int j = large_draw(s) % (i + 1), swap = roots[i];
            roots[i] = roots[j];
            roots[j] = swap;
        }
    }
    int priority = 4 * s->anchors;
    for (int attempt = 0; attempt < LARGE_TRIALS && s->budget.status == NSAT_OK; ++attempt) {
        if (s->search < 4 || attempt >= priority + others) break;
        int anchor = attempt < priority ? roots[attempt % s->anchors] : partial[attempt - priority];
        if (large_group(s, anchor)) {
            s->generated = 0;
            large_solve(s, before);
            large_collect(s);
            /* Rebuild dependencies promptly after a product reduction.
             * Preserve the original full sweep on the first pass. */
            if (s->pass && s->terms < s->k) break;
        }
        if (s->terms == s->k && before > s->literals &&
            (!s->anchors || (attempt + 1) % s->anchors == 0)) {
            if (!large_update(s)) break;
            before = s->literals;
        }
    }
}

bool progressive_large_chart_eligible(const WeightedMMCSPreparedRows *p, int columns, int k) {
    return p->on_rows > 0 && p->on_rows <= LARGE_ROWS && p->off_rows > 0 && p->off_rows <= LARGE_ROWS &&
           k > LITERAL_COVER_MAX_TERMS && k <= LARGE_TERMS && p->ninputs > 0 &&
           p->ninputs <= LARGE_WIDTH && columns > 0 && columns <= 65536;
}

void progressive_large_chart(const WeightedMMCSPreparedRows *p, int columns, const int *patterns,
                             const uint64_t *coverage, int limit, size_t memory,
                             ProgressiveCoverResult *result) {
    int k = result->cardinality, width = p->ninputs, words = p->on_column_words;
    if (!progressive_large_chart_eligible(p, columns, k) || result->exchange_candidate ||
        !memory || !result->solution || !patterns || !coverage) return;
    uint64_t start = ccubes_monotonic_nanoseconds(), deadline = 0;
    uint64_t reserve = result->native_exchange_reserve_nanoseconds;
    int initial_terms = k, initial_literals = 0;
    LargeSearch s = {.p = p, .k = k, .cols = columns, .patterns = patterns, .pool = coverage,
                     .terms = k, .limit = limit > 0 ? limit : width, .rng = 1,
                     .search = LARGE_SEARCH,
                     .budget.limits = {.memory_bytes = memory, .work = LARGE_SETUP}};
    NsatBudget *b = &s.budget;
    s.incumbent = nsat_alloc(b, k * width, sizeof(int));
    s.best = nsat_alloc(b, k * width, sizeof(int));
    s.masks = nsat_alloc(b, k * words, sizeof(uint64_t));
    s.points = nsat_alloc(b, p->on_rows, sizeof(LargePoint));
    s.destination = nsat_alloc(b, p->on_rows, sizeof(int));
    s.start = nsat_alloc(b, k + 1, sizeof(int));
    s.level = nsat_alloc(b, k, sizeof(int));
    s.core = nsat_alloc(b, k * LARGE_LEVELS, sizeof(LargeCore));
    s.kept = nsat_alloc(b, FULL_COLUMNS, sizeof(FullCube));

    /* The history is optional. Leave at least 6 MiB for the solver
     * and polisher before using spare workspace to retain columns. */
    size_t pattern_bytes = width * sizeof(int) + words * sizeof(uint64_t);
    size_t chart_bytes = sizeof(FullCube) + sizeof(int);
    size_t needed = (columns + k + LARGE_EXTRA) * chart_bytes +
                    LARGE_EXTRA * pattern_bytes + 6u * 1024 * 1024;
    size_t available = nsat_memory_available(b);
    if (available > needed) {
        size_t fit = (available - needed) / (pattern_bytes + chart_bytes + sizeof(int));
        s.capacity = fit < LARGE_HISTORY ? (int)fit : LARGE_HISTORY;
    }
    int extra = LARGE_EXTRA + s.capacity, n = columns + k + extra;
    s.extra = nsat_alloc(b, extra * width, sizeof(int));
    s.added = nsat_alloc(b, extra * words, sizeof(uint64_t));
    s.cost = nsat_alloc(b, n, sizeof(int));
    s.candidates = nsat_alloc(b, n, sizeof(FullCube));
    if (s.capacity) {
        s.slots = nsat_alloc(b, s.capacity, sizeof(int));
        if (s.slots) memset(s.slots, 0, s.capacity * sizeof(int));
    }
    if (b->status == NSAT_OK) {
        for (int j = 0; j < k; ++j)
            for (int i = 0; i < width; ++i)
                s.incumbent[j * width + i] = result->solution[i * k + j];
        for (int j = 0; j < columns + k; ++j) {
            const int *pattern = large_pattern(&s, j);
            int cost = 0;
            for (int i = 0; i < width; ++i) cost += pattern[i] != 0;
            s.cost[j] = cost;
            if (j >= columns) s.literals += cost;
        }
        memcpy(s.best, result->solution, k * width * sizeof(int));
        int idle = 0;
        while (s.pass < LARGE_PASSES) {
            int terms = s.terms, literals = s.literals, trials = s.trials;
            s.anchors = 0;
            large_run(&s);
            ++s.pass;
            if (s.terms < terms || s.literals < literals) {
                if (!progressive_solution_is_valid_prepared(p, s.terms, s.best)) break;
                available = nsat_memory_available(b);
                ProgressiveLiteralPolishStats stats;
                if (available && progressive_literal_polish(p, s.terms, s.best, 1,
                        PROGRESSIVE_LITERAL_POLISH_NODES, available, &stats))
                    s.literals = stats.literals_after;
                idle = 0;
            } else ++idle;
            if (s.pass == 1) {
                initial_terms = s.terms;
                initial_literals = s.literals;
                if (reserve) {
                    /* The first pass keeps its original limits. Further work
                     * uses time moved out of ordinary search, with a work cap. */
                    uint64_t now = ccubes_monotonic_nanoseconds();
                    deadline = reserve > UINT64_MAX - now ? UINT64_MAX : now + reserve;
                    b->limits.poll = expired;
                    b->limits.context = &deadline;
                    b->limits.work = LARGE_REPEAT_SETUP;
                    s.search += LARGE_REPEAT_SEARCH - LARGE_SEARCH;
                }
            }
            if (idle >= LARGE_IDLE || s.trials == trials || b->status != NSAT_OK ||
                s.search < 4 || s.pass == LARGE_PASSES || s.terms < 2 || !nsat_poll(b)) break;

            /* Save even the displaced polished products. Recompute private
             * points and transfer dependencies on the improved cover. */
            for (int i = 0; i < s.k; ++i)
                large_keep(&s, s.incumbent + i * width, s.masks + i * words, s.cost[columns + i]);
            large_resize(&s, s.terms);
            if (!large_update(&s)) break;
        }
    }
    free(s.slots);
    free(s.incumbent);
    free(s.extra);
    free(s.masks);
    free(s.added);
    free(s.points);
    free(s.destination);
    free(s.start);
    free(s.level);
    free(s.core);
    free(s.cost);
    free(s.candidates);
    free(s.kept);

    int before = 0;
    for (int i = 0; i < k * width; ++i) before += result->solution[i] != 0;
    if (s.terms > 0 && (s.terms < k || (s.literals > 0 && s.literals < before))) {
        PIstorage candidate = {.solmin = k};
        int after = fast_accept(&candidate, p, s.best, s.terms, before,
                                memory - (size_t)k * width * sizeof(int));
        s.best = NULL;
        if (candidate.solution) {
            result->exchange_candidate = candidate.solution;
            result->exchange_terms = candidate.solmin;
            s.literals = after;
        }
    }
    free(s.best);
    fprintf(stderr, "CCUBES_IPC_LARGE_CHART columns=%d anchors=%d trials=%d limited=%d "
                    "cover=%d->%d literals=%d->%d setup=%llu search=%llu setup_limited=%s "
                    "passes=%d retained=%d reused=%d first=%d/%d reserve=%.6f deadline=%s seconds=%.6f\n",
            columns, s.anchors, s.trials, s.limited, k, result->exchange_candidate ? s.terms : k,
            before, result->exchange_candidate ? s.literals : before,
            (unsigned long long)b->stats.work, (unsigned long long)((deadline ? LARGE_REPEAT_SEARCH : LARGE_SEARCH) - s.search),
            b->status == NSAT_OK ? "no" : "yes",
            s.pass, s.saved, s.reused, initial_terms, s.pass ? initial_literals : before,
            reserve / 1e9, b->stats.stop == NSAT_STOP_CANCELLED ? "yes" : "no",
            (ccubes_monotonic_nanoseconds() - start) / 1e9);
}
