/*
    Copyright (c) 2016–2026, Adrian Dusa
    All rights reserved.

    License: Academic Non-Commercial License (see LICENSE file for details).
    SPDX-License-Identifier: LicenseRef-ANCL-AdrianDusa
*/

#include "progressive_literal_polish.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ccubes_threads.h"
#include "progressive_validation.h"

#define POLISH_MAX_PASSES 4
#define POLISH_MIN_RELATIVE_YIELD 0.25

static uint64_t low_bits_mask(int count) {
    if (count <= 0) return 0;
    if (count >= 64) return UINT64_MAX;
    return (UINT64_C(1) << count) - 1u;
}

static int popcount_words(const uint64_t *bits, int words) {
    int total = 0;
    for (int word = 0; word < words; ++word) {
        total += __builtin_popcountll(bits[word]);
    }
    return total;
}

static double polish_monotonic_seconds(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + (double)now.tv_nsec / 1e9;
}

static bool polish_checked_mul_size(
    size_t left,
    size_t right,
    size_t *result
) {
    if (!result || (left != 0 && right > SIZE_MAX / left)) return false;
    *result = left * right;
    return true;
}

static bool polish_add_allocation(
    size_t *total,
    size_t count,
    size_t item_size
) {
    size_t bytes = 0;
    if (
        !total ||
        !polish_checked_mul_size(count, item_size, &bytes) ||
        *total > SIZE_MAX - bytes
    ) {
        return false;
    }
    *total += bytes;
    return true;
}

/*
 * Minimum set cover over the OFF rows. Each candidate literal contributes the
 * set of OFF rows it excludes, so a cover of every OFF row is exactly a valid
 * cube support. Branching selects the first still-uncovered OFF row and tries
 * every literal excluding it, which is complete: any solution must contain one
 * of them.
 *
 * `remaining_stack` is private to one worker. Reusing one word slice per
 * recursion depth avoids an allocation at every search node; output 003
 * previously performed more than one hundred million such allocations. When
 * the configured memory envelope permits it, an optional per-depth active list
 * carries the still-relevant candidate indices: a candidate whose mask is
 * disjoint from the current remaining set can never cover a row in any
 * descendant, because remaining only shrinks, so it is dropped from the list
 * once detected. Without that optional scratch, every candidate is scanned in
 * the original order. The prune bound below is the
 * reach of the original search: depth + ceil(outstanding / reach) >= best,
 * where reach is the largest single-candidate coverage. That prunes exactly
 * when reach <= (outstanding - 1) / (best - depth - 1), the divisor being
 * positive by the earlier depth check. Scanning the candidates in order and
 * stopping as soon as one exceeds that threshold decides the same prune
 * without computing every coverage or the exact maximum, and the all-zero
 * case (reach <= 0) is covered by the same comparison.
 */
typedef struct {
    int off_words;
    int candidate_count;
    const uint64_t *masks;      /* candidate_count * off_words */
    int best;
    int *best_choice;
    int *current_choice;
    uint64_t *remaining_stack;  /* (candidate_count + 1) * off_words */
    int *active_stack;          /* (candidate_count + 1) * candidate_count */
    int *excluded_next; /* Worker scratch borrowed from the proposal pattern. */
    uint64_t nodes;
    uint64_t node_limit;
    bool limit_reached;
} PolishCoverSearch;

/* An OFF row excluded by just one eligible literal forces that literal
 * into every valid support. Use the next recursion slice as scratch before
 * branching starts. Each candidate is selected at most once, even if
 * several OFF rows force it. */
static int select_forced_literals(PolishCoverSearch *search, uint64_t *remaining) {
    const int words = search->off_words;
    uint64_t *unique = remaining + words;
    for (int word = 0; word < words; ++word) {
        uint64_t seen = 0;
        uint64_t repeated = 0;
        for (int candidate = 0; candidate < search->candidate_count; ++candidate) {
            const uint64_t excluded = search->masks[(size_t)candidate * words + word];
            repeated |= seen & excluded;
            seen |= excluded;
        }
        /* A reassigned group can have an OFF point inside its hull. */
        if (remaining[word] & ~seen) return search->best;
        unique[word] = seen & ~repeated;
    }

    int forced = 0;
    for (int candidate = 0; candidate < search->candidate_count; ++candidate) {
        const uint64_t *mask = search->masks + (size_t)candidate * words;
        for (int word = 0; word < words; ++word) {
            if (!(unique[word] & mask[word])) continue;
            search->current_choice[forced++] = candidate;
            for (int w = 0; w < words; ++w) remaining[w] &= ~mask[w];
            break;
        }
    }
    return forced;
}

enum { POLISH_AVAILABLE = -1, POLISH_EXCLUSION_END = -2 };

/*
 * Sibling exclusions can leave an uncovered OFF row with no eligible literal
 * or force a unique literal into every completion. Use the next depth's mask
 * for the unique rows and select each distinct forced literal once. Clearing
 * the rows it covers does not change the eligible sets of surviving rows.
 * Return -1 if no completion can strictly improve the incumbent.
 */
static int propagate_exclusions(
    PolishCoverSearch *search,
    uint64_t *remaining,
    const int *active,
    int active_count,
    int depth
) {
    const int words = search->off_words;
    uint64_t *unique = &search->remaining_stack[(size_t)(depth + 1) * words];
    const bool use_active = search->active_stack != NULL;
    bool has_units = false;
    for (int w = 0; w < words; ++w) {
        unique[w] = 0;
        const uint64_t need = remaining[w];
        if (!need) continue;
        uint64_t seen = 0, repeated = 0;
        for (int i = 0; i < active_count; ++i) {
            const int candidate = use_active ? active[i] : i;
            if (search->excluded_next[candidate] != POLISH_AVAILABLE) continue;
            const uint64_t bits = search->masks[(size_t)candidate * words + w];
            repeated |= seen & bits;
            seen |= bits;
            if (!(need & ~repeated)) break;
        }
        if (need & ~seen) return -1;
        unique[w] = need & ~repeated;
        has_units |= unique[w] != 0;
    }
    if (!has_units) return 0;

    int forced = 0;
    for (int i = 0; i < active_count; ++i) {
        const int candidate = use_active ? active[i] : i;
        if (search->excluded_next[candidate] != POLISH_AVAILABLE) continue;
        const uint64_t *mask = search->masks + (size_t)candidate * words;
        for (int w = 0; w < words; ++w) {
            if (!(unique[w] & mask[w])) continue;
            if (depth + forced + 1 >= search->best) return -1;
            search->current_choice[depth + forced++] = candidate;
            for (int k = 0; k < words; ++k) remaining[k] &= ~mask[k];
            break;
        }
    }
    return forced;
}

static void polish_cover_search(
    PolishCoverSearch *search,
    uint64_t *remaining,
    const int *active,
    int active_count,
    int depth,
    bool propagate
) {
    if (search->limit_reached) return;
    if (++search->nodes > search->node_limit) {
        search->limit_reached = true;
        return;
    }

    int uncovered;
scan_remaining:
    uncovered = -1;
    for (int word = 0; word < search->off_words; ++word) {
        if (remaining[word]) {
            uncovered = word * 64 + __builtin_ctzll(remaining[word]);
            break;
        }
    }
    if (uncovered < 0) {
        search->best = depth;
        memcpy(
            search->best_choice,
            search->current_choice,
            (size_t)depth * sizeof(int)
        );
        return;
    }
    if (depth + 1 >= search->best) return;

    const int outstanding = popcount_words(remaining, search->off_words);
    const int threshold =
        (outstanding - 1) / (search->best - depth - 1);
    const bool use_active = search->active_stack != NULL;
    int *child_active = use_active
        ? &search->active_stack[
            (size_t)(depth + 1) * (size_t)search->candidate_count
        ]
        : NULL;
    int child_count = 0;
    bool can_improve = false;
    for (int ai = 0; ai < active_count; ++ai) {
        const int candidate = use_active ? active[ai] : ai;
        if (search->excluded_next[candidate] != POLISH_AVAILABLE) continue;
        const uint64_t *mask = &search->masks[
            (size_t)candidate * (size_t)search->off_words
        ];
        int covered = 0;
        for (int word = 0; word < search->off_words; ++word) {
            covered += __builtin_popcountll(mask[word] & remaining[word]);
        }
        if (covered > threshold) {
            can_improve = true;
            /*
             * The exceeding candidate decides the prune; the unscanned
             * remainder keeps its unknown status and stays active.
             */
            while (use_active && ai < active_count) {
                child_active[child_count++] = active[ai++];
            }
            break;
        }
        if (use_active && covered > 0) {
            child_active[child_count++] = candidate;
        }
    }
    if (!can_improve) return;
    if (propagate) {
        const int forced = propagate_exclusions(
            search, remaining, active, active_count, depth
        );
        if (forced < 0) return;
        if (forced > 0) {
            /* Resume after forcing without charging a second node visit. */
            depth += forced;
            propagate = false;
            goto scan_remaining;
        }
    }

    uint64_t *next = &search->remaining_stack[
        (size_t)(depth + 1) * (size_t)search->off_words
    ];
    const int word_index = uncovered / 64;
    const uint64_t row_bit = UINT64_C(1) << (uncovered % 64);
    const int branch_count = use_active
        ? child_count
        : search->candidate_count;
    int excluded_head = POLISH_EXCLUSION_END;
    for (int ai = 0; ai < branch_count; ++ai) {
        const int candidate = use_active ? child_active[ai] : ai;
        if (search->excluded_next[candidate] != POLISH_AVAILABLE) continue;
        const uint64_t *mask = &search->masks[
            (size_t)candidate * (size_t)search->off_words
        ];
        if (!(mask[word_index] & row_bit)) continue;
        for (int word = 0; word < search->off_words; ++word) {
            next[word] = remaining[word] & ~mask[word];
        }
        search->current_choice[depth] = candidate;
        polish_cover_search(
            search,
            next,
            use_active ? child_active : NULL,
            branch_count,
            depth + 1,
            excluded_head != POLISH_EXCLUSION_END
        );
        if (search->limit_reached) break;
        /* Assign a support to the first branch-row literal it contains.
         * Keep this literal unavailable to subsequent siblings and their
         * descendants. The list records only this node's exclusions. */
        search->excluded_next[candidate] = excluded_head;
        excluded_head = candidate;
    }
    while (excluded_head != POLISH_EXCLUSION_END) {
        const int previous = search->excluded_next[excluded_head];
        search->excluded_next[excluded_head] = POLISH_AVAILABLE;
        excluded_head = previous;
    }
}

static int private_rows_from_counts(
    const uint64_t *own,
    const int *cover_counts,
    int on_rows,
    int on_words,
    uint64_t *private_rows
) {
    memset(private_rows, 0, (size_t)on_words * sizeof(uint64_t));
    int count = 0;
    for (int word = 0; word < on_words; ++word) {
        uint64_t bits = own[word];
        while (bits) {
            const int bit = __builtin_ctzll(bits);
            const int row = word * 64 + bit;
            if (row < on_rows && cover_counts[row] == 1) {
                private_rows[word] |= UINT64_C(1) << bit;
                count++;
            }
            bits &= bits - 1u;
        }
    }
    return count;
}

typedef struct {
    const WeightedMMCSPreparedRows *prepared;
    int cardinality;
    int ninputs;
    int on_rows;
    int on_words;
    int off_rows;
    int off_words;
    int off_stride;
    const int *solution;
    const uint64_t *coverage;
    const int *cover_counts;
    uint64_t node_limit;

    int *proposal_patterns;              /* cube-major */
    uint64_t *proposal_coverage;         /* cube-major */
    int *proposal_support;
    unsigned char *proposal_valid;
    unsigned char *proposal_limited;
    uint64_t *proposal_nodes;

    uint64_t *private_rows;              /* worker-major */
    uint64_t *masks;                     /* worker-major */
    uint64_t *remaining_stack;           /* worker-major */
    int *pattern;                        /* worker-major */
    int *agreement;                      /* worker-major */
    int *candidate_input;                /* worker-major */
    int *best_choice;                    /* worker-major */
    int *current_choice;                 /* worker-major */
    int *active_stack;                   /* worker-major */
    atomic_uint_fast64_t next_cube;      /* dynamic work claim */
} PolishProposalContext;

/* Fit a legal cube to the worker's required ON rows. Zero means no
 * support below the exclusive limit was found. OFF is nonempty. */
static int fit_rows(PolishProposalContext *context, int worker_id, int private_count,
                    int support, uint64_t node_limit, uint64_t *nodes, unsigned char *limited) {
    const int ninputs = context->ninputs;
    const int on_words = context->on_words;
    const int off_words = context->off_words;
    const int off_stride = context->off_stride;
    uint64_t *private_rows = &context->private_rows[
        (size_t)worker_id * (size_t)on_words
    ];
    uint64_t *masks = &context->masks[
        (size_t)worker_id * (size_t)ninputs * (size_t)off_stride
    ];
    uint64_t *remaining_stack = &context->remaining_stack[
        (size_t)worker_id * ((size_t)ninputs + 1u) * (size_t)off_stride
    ];
    int *pattern = &context->pattern[(size_t)worker_id * (size_t)ninputs];
    int *agreement = &context->agreement[
        (size_t)worker_id * (size_t)ninputs
    ];
    int *candidate_input = &context->candidate_input[
        (size_t)worker_id * (size_t)ninputs
    ];
    int *best_choice = &context->best_choice[
        (size_t)worker_id * (size_t)ninputs
    ];
    int *current_choice = &context->current_choice[
        (size_t)worker_id * (size_t)ninputs
    ];
    int *active_stack = context->active_stack
        ? &context->active_stack[
            (size_t)worker_id * ((size_t)ninputs + 1u) * (size_t)ninputs
        ]
        : NULL;

    int candidates = 0;
    for (int input = 0; input < ninputs; ++input) {
        const uint64_t *column = &context->prepared->on_columns[
            (size_t)input * (size_t)on_words
        ];
        int ones = 0;
        for (int word = 0; word < on_words; ++word) {
            ones += __builtin_popcountll(private_rows[word] & column[word]);
        }
        if (ones == private_count) {
            agreement[input] = 2;
        } else if (ones == 0) {
            agreement[input] = 1;
        } else {
            agreement[input] = 0;
            continue;
        }
        if (context->prepared->polarity &&
            agreement[input] != context->prepared->polarity[input]) continue;
        uint64_t *mask = &masks[
            (size_t)candidates * (size_t)off_stride
        ];
        const uint64_t *off_column = &context->prepared->off_columns[
            (size_t)input * (size_t)off_words
        ];
        for (int word = 0; word < off_words; ++word) {
            uint64_t bits = off_column[word];
            if (agreement[input] == 2) bits = ~bits;
            const int rest = context->off_rows - word * 64;
            if (rest < 64) bits &= low_bits_mask(rest);
            mask[word] = bits;
        }
        candidate_input[candidates++] = input;
    }
    if (candidates <= 0) return 0;
    if (support > candidates + 1) support = candidates + 1;

    uint64_t *remaining = remaining_stack;
    for (int word = 0; word < off_words; ++word) {
        const int rest = context->off_rows - word * 64;
        remaining[word] = rest < 64 ? low_bits_mask(rest) : UINT64_MAX;
    }
    if (active_stack) {
        for (int candidate = 0; candidate < candidates; ++candidate) {
            active_stack[candidate] = candidate;
        }
    }

    PolishCoverSearch search = {
        .off_words = off_words,
        .candidate_count = candidates,
        .masks = masks,
        .best = support,
        .best_choice = best_choice,
        .current_choice = current_choice,
        .remaining_stack = remaining_stack,
        .excluded_next = pattern,
        .active_stack = active_stack,
        .nodes = 0,
        .node_limit = node_limit,
        .limit_reached = false
    };
    const int forced = select_forced_literals(&search, remaining);
    if (forced >= support) return 0;
    for (int i = 0; i < candidates; ++i) search.excluded_next[i] = POLISH_AVAILABLE;
    polish_cover_search(&search, remaining, active_stack, candidates, forced, false);
    *nodes = search.nodes;
    *limited = search.limit_reached;
    if (search.best >= support) return 0;

    memset(pattern, 0, (size_t)ninputs * sizeof(int));
    for (int pick = 0; pick < search.best; ++pick) {
        const int input = candidate_input[best_choice[pick]];
        pattern[input] = agreement[input];
    }
    return search.best;
}

static void propose_cube(
    PolishProposalContext *context,
    int cube,
    int worker_id
) {
    const int ninputs = context->ninputs;
    const int on_words = context->on_words;
    uint64_t *private_rows = context->private_rows + (size_t)worker_id * on_words;
    int *pattern = context->pattern + (size_t)worker_id * ninputs;
    int support = 0;
    for (int input = 0; input < ninputs; ++input) {
        support += context->solution[
            (size_t)input * (size_t)context->cardinality + (size_t)cube
        ] != 0;
    }
    if (support <= 1) return;

    const uint64_t *own = &context->coverage[
        (size_t)cube * (size_t)on_words
    ];
    const int private_count = private_rows_from_counts(
        own,
        context->cover_counts,
        context->on_rows,
        on_words,
        private_rows
    );
    if (private_count <= 0) return;

    int best = fit_rows(context, worker_id, private_count, support, context->node_limit,
                        &context->proposal_nodes[cube], &context->proposal_limited[cube]);
    if (!best) return;
    uint64_t *candidate_coverage = &context->proposal_coverage[
        (size_t)cube * (size_t)on_words
    ];
    if (!progressive_pattern_coverage_prepared(
        context->prepared,
        pattern,
        candidate_coverage
    )) {
        return;
    }
    memcpy(
        &context->proposal_patterns[(size_t)cube * (size_t)ninputs],
        pattern,
        (size_t)ninputs * sizeof(int)
    );
    context->proposal_support[cube] = best;
    context->proposal_valid[cube] = 1;
}

static void polish_proposal_worker(
    uint64_t start,
    uint64_t end,
    uint64_t stride,
    int worker_id,
    int worker_count,
    void *data
) {
    (void)start;
    (void)end;
    (void)stride;
    (void)worker_count;
    PolishProposalContext *context = (PolishProposalContext *)data;
    /*
     * Cubes are independent and write disjoint per-cube proposal slots, so
     * the assignment of cubes to workers does not change any result.
     * Dynamic claiming evens out the heavy-tailed per-cube search cost
     * that a fixed strided partition would leave imbalanced.
     */
    for (;;) {
        uint64_t cube = atomic_fetch_add_explicit(
            &context->next_cube,
            1,
            memory_order_relaxed
        );
        if (cube >= (uint64_t)context->cardinality) break;
        propose_cube(context, (int)cube, worker_id);
    }
}

static void update_cover_counts(
    int *cover_counts,
    int on_rows,
    int on_words,
    const uint64_t *old_coverage,
    const uint64_t *new_coverage
) {
    for (int word = 0; word < on_words; ++word) {
        uint64_t removed = old_coverage[word] & ~new_coverage[word];
        while (removed) {
            const int row = word * 64 + __builtin_ctzll(removed);
            if (row < on_rows) cover_counts[row]--;
            removed &= removed - 1u;
        }
        uint64_t added = new_coverage[word] & ~old_coverage[word];
        while (added) {
            const int row = word * 64 + __builtin_ctzll(added);
            if (row < on_rows) cover_counts[row]++;
            added &= added - 1u;
        }
    }
}

/* A pair must retain the points covered by these two cubes and by no
 * other cube. This includes rows with two owners as well as private rows.
 * Keep the residual small enough to enumerate its bipartitions. */
#define PAIR_MAX_ROWS 12

static int pair_residual(const PolishProposalContext *c, int a, int b, int *rows) {
    const uint64_t *left = c->coverage + (size_t)a * c->on_words;
    const uint64_t *right = c->coverage + (size_t)b * c->on_words;
    int count = 0;
    for (int w = 0; w < c->on_words; ++w) {
        uint64_t bits = left[w] | right[w];
        while (bits) {
            int r = 64 * w + __builtin_ctzll(bits);
            uint64_t bit = UINT64_C(1) << (r % 64);
            int owners = (left[w] & right[w] & bit) ? 2 : 1;
            if (c->cover_counts[r] == owners) {
                if (count == PAIR_MAX_ROWS) return 0;
                rows[count++] = r;
            }
            bits &= bits - 1;
        }
    }
    return count;
}

/* Fit one nonempty group. Reserve one unit for building the OFF masks even
 * when the hull is infeasible and the support search visits no nodes. */
static int fit_group(PolishProposalContext *c, const int *rows, unsigned group,
                     int bound, uint64_t *work, uint64_t *nodes) {
    if (!*work || bound <= 1) return 0;
    --*work;
    if (!*work) return 0;
    memset(c->private_rows, 0, (size_t)c->on_words * sizeof(uint64_t));
    for (unsigned bits = group; bits; bits &= bits - 1) {
        int r = rows[__builtin_ctz(bits)];
        c->private_rows[r / 64] |= UINT64_C(1) << (r % 64);
    }
    uint64_t visited = 0;
    unsigned char limited = 0;
    int support = fit_rows(c, 0, __builtin_popcount(group), bound, *work, &visited, &limited);
    *work = limited ? 0 : *work - visited;
    /* The recursive search counts the rejected visit that stops it. */
    *nodes += limited ? visited - 1 : visited;
    return support;
}

/* Keep the largest strict saving on this snapshot. The first row always
 * belongs to the first group, eliminating the symmetric assignment. */
static int improve_pair(PolishProposalContext *c, int *solution, uint64_t *coverage,
                        int *counts, uint64_t *work, uint64_t *nodes, int *examined) {
    const int k = c->cardinality, width = c->ninputs, words = c->on_words;
    int rows[PAIR_MAX_ROWS], best[2] = {0}, saving = 0;
    int *winner = c->proposal_patterns;
    int *left = winner + 2 * (size_t)width;
    for (int t = 0; t < k; ++t) {
        int support = 0;
        for (int i = 0; i < width; ++i) support += solution[(size_t)i * k + t] != 0;
        c->proposal_support[t] = support;
    }
    for (int a = 0; a < k && *work; ++a) {
        for (int b = a + 1; b < k && *work; ++b) {
            --*work;
            ++*examined;
            int cost = c->proposal_support[a] + c->proposal_support[b];
            if (cost <= saving + 2) continue;
            int n = pair_residual(c, a, b, rows);
            if (n < 2) continue;
            unsigned all = (1u << n) - 1;
            unsigned blocked = 0;
            for (unsigned group = 1; group < all && *work; group += 2) {
                if (group & blocked) {
                    --*work;
                    continue;
                }
                int target = cost - saving;
                if (target <= 2) break;
                int x = fit_group(c, rows, group, target - 1, work, nodes);
                if (!x) {
                    /* Adding rows cannot make a support cheaper. If even
                     * the anchor alone fails, no split can win. If an
                     * anchor and one other row fail, keep them apart. */
                    if (group == 1) break;
                    if (__builtin_popcount(group) == 2) blocked |= group ^ 1u;
                    continue;
                }
                memcpy(left, c->pattern, (size_t)width * sizeof(int));
                int y = fit_group(c, rows, all ^ group, target - x, work, nodes);
                if (!y || !memcmp(left, c->pattern, (size_t)width * sizeof(int))) continue;
                /* Both products cover required rows, so neither can be a
                 * duplicate of a term held fixed outside this pair. */
                best[0] = a;
                best[1] = b;
                saving = cost - x - y;
                memcpy(winner, left, (size_t)width * sizeof(int));
                memcpy(winner + width, c->pattern, (size_t)width * sizeof(int));
            }
        }
    }
    if (!saving) return 0;
    for (int side = 0; side < 2; ++side) {
        const int *pattern = winner + (size_t)side * width;
        uint64_t *old = coverage + (size_t)best[side] * words;
        if (!progressive_pattern_coverage_prepared(c->prepared, pattern, c->proposal_coverage))
            return -1;
        update_cover_counts(counts, c->on_rows, words, old, c->proposal_coverage);
        memcpy(old, c->proposal_coverage, (size_t)words * sizeof(uint64_t));
        for (int i = 0; i < width; ++i)
            solution[(size_t)i * k + best[side]] = pattern[i];
    }
    return saving;
}

static bool run_polish(
    bool pairs,
    const WeightedMMCSPreparedRows *prepared,
    int cardinality,
    int *solution,
    int requested_threads,
    uint64_t node_limit,
    uint64_t memory_budget_bytes,
    ProgressiveLiteralPolishStats *stats
) {
    if (stats) memset(stats, 0, sizeof(*stats));
    if (
        !prepared ||
        !solution ||
        cardinality <= 0 ||
        prepared->ninputs <= 0 ||
        prepared->on_rows <= 0 ||
        requested_threads <= 0
    ) {
        return true;
    }

    const double started = polish_monotonic_seconds();
    const int ninputs = prepared->ninputs;
    const int on_rows = prepared->on_rows;
    const int on_words = prepared->on_column_words;
    const int off_rows = prepared->off_rows;
    const int off_words = prepared->off_column_words;
    const int off_stride = off_words > 0 ? off_words : 1;
    int threads = ccubes_effective_thread_count(requested_threads);
    if (threads > cardinality) threads = cardinality;
    if (threads < 1) threads = 1;

    const size_t input_depths = (size_t)ninputs + 1u;
    size_t solution_values = 0;
    size_t coverage_words = 0;
    size_t masks_per_worker = 0;
    size_t remaining_per_worker = 0;
    size_t active_per_worker = 0;
    if (
        !polish_checked_mul_size(
            (size_t)ninputs,
            (size_t)cardinality,
            &solution_values
        ) ||
        !polish_checked_mul_size(
            (size_t)cardinality,
            (size_t)on_words,
            &coverage_words
        ) ||
        !polish_checked_mul_size(
            (size_t)ninputs,
            (size_t)off_stride,
            &masks_per_worker
        ) ||
        !polish_checked_mul_size(
            input_depths,
            (size_t)off_stride,
            &remaining_per_worker
        ) ||
        !polish_checked_mul_size(
            input_depths,
            (size_t)ninputs,
            &active_per_worker
        )
    ) {
        return false;
    }

    /* Pair search keeps a winning pair and one temporary left product. */
    size_t proposal_values = solution_values;
    size_t proposal_words = pairs ? (size_t)on_words : coverage_words;
    if (pairs && !polish_checked_mul_size(3, (size_t)ninputs, &proposal_values)) return false;
    size_t fixed_bytes = 0;
    size_t per_worker_bytes = 0;
    size_t active_per_worker_bytes = 0;
    bool sizes_valid =
        polish_add_allocation(&fixed_bytes, solution_values, sizeof(int)) &&
        polish_add_allocation(&fixed_bytes, proposal_values, sizeof(int)) &&
        polish_add_allocation(
            &fixed_bytes,
            coverage_words,
            sizeof(uint64_t)
        ) &&
        polish_add_allocation(
            &fixed_bytes,
            proposal_words,
            sizeof(uint64_t)
        ) &&
        polish_add_allocation(
            &fixed_bytes,
            (size_t)on_rows,
            sizeof(int)
        ) &&
        polish_add_allocation(
            &fixed_bytes,
            (size_t)cardinality,
            sizeof(int)
        ) &&
        polish_add_allocation(
            &fixed_bytes,
            (size_t)cardinality,
            sizeof(unsigned char)
        ) &&
        polish_add_allocation(
            &fixed_bytes,
            (size_t)cardinality,
            sizeof(unsigned char)
        ) &&
        polish_add_allocation(
            &fixed_bytes,
            (size_t)cardinality,
            sizeof(uint64_t)
        ) &&
        polish_add_allocation(
            &fixed_bytes,
            (size_t)on_words,
            sizeof(uint64_t)
        ) &&
        polish_add_allocation(
            &per_worker_bytes,
            (size_t)on_words,
            sizeof(uint64_t)
        ) &&
        polish_add_allocation(
            &per_worker_bytes,
            masks_per_worker,
            sizeof(uint64_t)
        ) &&
        polish_add_allocation(
            &per_worker_bytes,
            remaining_per_worker,
            sizeof(uint64_t)
        );
    for (int array = 0; array < 5 && sizes_valid; ++array) {
        sizes_valid = polish_add_allocation(
            &per_worker_bytes,
            (size_t)ninputs,
            sizeof(int)
        );
    }
    sizes_valid = sizes_valid && polish_add_allocation(
        &active_per_worker_bytes,
        active_per_worker,
        sizeof(int)
    );
    if (!sizes_valid) return false;

    if (memory_budget_bytes > 0) {
        const size_t budget = memory_budget_bytes > (uint64_t)SIZE_MAX
            ? SIZE_MAX
            : (size_t)memory_budget_bytes;
        if (fixed_bytes > budget || per_worker_bytes > budget - fixed_bytes) {
            return false;
        }
        size_t budget_threads = (budget - fixed_bytes) / per_worker_bytes;
        if (budget_threads < (size_t)threads) threads = (int)budget_threads;
        if (threads < 1) return false;
    }

    size_t worker_bytes = 0;
    if (!polish_checked_mul_size(
        (size_t)threads,
        per_worker_bytes,
        &worker_bytes
    ) || fixed_bytes > SIZE_MAX - worker_bytes) {
        return false;
    }
    const size_t base_allocated_bytes = fixed_bytes + worker_bytes;
    size_t active_list_bytes = 0;
    bool use_active_lists = memory_budget_bytes > 0 &&
        polish_checked_mul_size(
            (size_t)threads,
            active_per_worker_bytes,
            &active_list_bytes
        );
    if (use_active_lists) {
        const uint64_t base = (uint64_t)base_allocated_bytes;
        use_active_lists =
            base <= memory_budget_bytes &&
            active_list_bytes <= memory_budget_bytes - base;
    }
    if (!use_active_lists) active_list_bytes = 0;

    int *original_solution = (int *)malloc(solution_values * sizeof(int));
    uint64_t *coverage = (uint64_t *)calloc(
        coverage_words,
        sizeof(uint64_t)
    );
    int *cover_counts = (int *)calloc((size_t)on_rows, sizeof(int));
    int *proposal_patterns = (int *)calloc(
        proposal_values,
        sizeof(int)
    );
    uint64_t *proposal_coverage = (uint64_t *)calloc(
        proposal_words,
        sizeof(uint64_t)
    );
    int *proposal_support = (int *)calloc(
        (size_t)cardinality,
        sizeof(int)
    );
    unsigned char *proposal_valid = (unsigned char *)calloc(
        (size_t)cardinality,
        sizeof(unsigned char)
    );
    unsigned char *proposal_limited = (unsigned char *)calloc(
        (size_t)cardinality,
        sizeof(unsigned char)
    );
    uint64_t *proposal_nodes = (uint64_t *)calloc(
        (size_t)cardinality,
        sizeof(uint64_t)
    );
    uint64_t *private_rows = (uint64_t *)malloc(
        (size_t)threads * (size_t)on_words * sizeof(uint64_t)
    );
    uint64_t *masks = (uint64_t *)malloc(
        (size_t)threads * (size_t)ninputs * (size_t)off_stride *
        sizeof(uint64_t)
    );
    uint64_t *remaining_stack = (uint64_t *)malloc(
        (size_t)threads * input_depths * (size_t)off_stride *
        sizeof(uint64_t)
    );
    int *pattern = (int *)malloc(
        (size_t)threads * (size_t)ninputs * sizeof(int)
    );
    int *agreement = (int *)malloc(
        (size_t)threads * (size_t)ninputs * sizeof(int)
    );
    int *candidate_input = (int *)malloc(
        (size_t)threads * (size_t)ninputs * sizeof(int)
    );
    int *best_choice = (int *)malloc(
        (size_t)threads * (size_t)ninputs * sizeof(int)
    );
    int *current_choice = (int *)malloc(
        (size_t)threads * (size_t)ninputs * sizeof(int)
    );
    int *active_stack = use_active_lists
        ? (int *)malloc(active_list_bytes)
        : NULL;
    if (use_active_lists && !active_stack) {
        use_active_lists = false;
        active_list_bytes = 0;
    }
    uint64_t *commit_private_rows = (uint64_t *)malloc(
        (size_t)on_words * sizeof(uint64_t)
    );
    if (
        !original_solution || !coverage || !cover_counts ||
        !proposal_patterns || !proposal_coverage || !proposal_support ||
        !proposal_valid || !proposal_limited || !proposal_nodes ||
        !private_rows || !masks || !remaining_stack || !pattern ||
        !agreement || !candidate_input || !best_choice ||
        !current_choice || !commit_private_rows
    ) {
        free(original_solution); free(coverage); free(cover_counts);
        free(proposal_patterns); free(proposal_coverage);
        free(proposal_support); free(proposal_valid);
        free(proposal_limited); free(proposal_nodes);
        free(private_rows); free(masks); free(remaining_stack);
        free(pattern); free(agreement); free(candidate_input);
        free(best_choice); free(current_choice); free(active_stack);
        free(commit_private_rows);
        return false;
    }
    memcpy(original_solution, solution, solution_values * sizeof(int));

    for (int cube = 0; cube < cardinality; ++cube) {
        int *worker_pattern = pattern;
        for (int input = 0; input < ninputs; ++input) {
            worker_pattern[input] = solution[
                (size_t)input * (size_t)cardinality + (size_t)cube
            ];
        }
        if (!progressive_pattern_coverage_prepared(
            prepared,
            worker_pattern,
            &coverage[(size_t)cube * (size_t)on_words]
        )) {
            memcpy(solution, original_solution, solution_values * sizeof(int));
            goto failed;
        }
    }
    for (int cube = 0; cube < cardinality; ++cube) {
        const uint64_t *own = &coverage[(size_t)cube * (size_t)on_words];
        for (int word = 0; word < on_words; ++word) {
            uint64_t bits = own[word];
            while (bits) {
                const int row = word * 64 + __builtin_ctzll(bits);
                if (row < on_rows) cover_counts[row]++;
                bits &= bits - 1u;
            }
        }
    }

    int literals_before = 0;
    for (size_t value = 0; value < solution_values; ++value) {
        literals_before += solution[value] != 0;
    }

    int passes = 0;
    int reduced = 0;
    int examined = 0;
    int proposals = 0;
    int stale = 0;
    uint64_t nodes = 0;
    bool limit_reached = false;
    int previous_pass_reduced = 0;
    uint64_t work = node_limit;
    if (pairs) {
        /* Charge all passes to one budget. Wide groups and long bitsets
         * make each support search more expensive. */
        uint64_t scale = (uint64_t)ninputs * ((uint64_t)on_words + off_words);
        uint64_t cap = scale ? PROGRESSIVE_PAIR_CELL_BUDGET / scale : 0;
        if (work > cap) work = cap;
    }
    while (passes < POLISH_MAX_PASSES) {
        const int reduced_before_pass = reduced;
        passes++;
        memset(proposal_valid, 0, (size_t)cardinality);
        memset(proposal_limited, 0, (size_t)cardinality);
        memset(proposal_nodes, 0, (size_t)cardinality * sizeof(uint64_t));

        PolishProposalContext context = {
            .prepared = prepared,
            .cardinality = cardinality,
            .ninputs = ninputs,
            .on_rows = on_rows,
            .on_words = on_words,
            .off_rows = off_rows,
            .off_words = off_words,
            .off_stride = off_stride,
            .solution = solution,
            .coverage = coverage,
            .cover_counts = cover_counts,
            .node_limit = node_limit,
            .proposal_patterns = proposal_patterns,
            .proposal_coverage = proposal_coverage,
            .proposal_support = proposal_support,
            .proposal_valid = proposal_valid,
            .proposal_limited = proposal_limited,
            .proposal_nodes = proposal_nodes,
            .private_rows = private_rows,
            .masks = masks,
            .remaining_stack = remaining_stack,
            .pattern = pattern,
            .agreement = agreement,
            .candidate_input = candidate_input,
            .best_choice = best_choice,
            .current_choice = current_choice,
            .active_stack = active_stack
        };
        if (pairs) {
            int saving = improve_pair(&context, solution, coverage, cover_counts,
                                      &work, &nodes, &examined);
            if (saving < 0 || (saving && !progressive_solution_is_valid_prepared(
                    prepared, cardinality, solution))) {
                memcpy(solution, original_solution, solution_values * sizeof(int));
                goto failed;
            }
            limit_reached = !work;
            if (!saving) break;
            ++reduced;
            if (!work) break;
            continue;
        }
        atomic_store_explicit(
            &context.next_cube,
            0,
            memory_order_relaxed
        );
        if (!ccubes_parallel_for(
            0,
            (uint64_t)cardinality,
            threads,
            true,
            polish_proposal_worker,
            &context
        )) {
            memcpy(solution, original_solution, solution_values * sizeof(int));
            goto failed;
        }

        examined += cardinality;
        for (int cube = 0; cube < cardinality; ++cube) {
            nodes += proposal_nodes[cube];
            if (proposal_limited[cube]) limit_reached = true;
            if (proposal_valid[cube]) proposals++;
        }

        for (int cube = 0; cube < cardinality; ++cube) {
            if (!proposal_valid[cube]) continue;
            int current_support = 0;
            for (int input = 0; input < ninputs; ++input) {
                current_support += solution[
                    (size_t)input * (size_t)cardinality + (size_t)cube
                ] != 0;
            }
            if (proposal_support[cube] >= current_support) continue;

            uint64_t *old_coverage = &coverage[
                (size_t)cube * (size_t)on_words
            ];
            const uint64_t *new_coverage = &proposal_coverage[
                (size_t)cube * (size_t)on_words
            ];
            const int live_private = private_rows_from_counts(
                old_coverage,
                cover_counts,
                on_rows,
                on_words,
                commit_private_rows
            );
            /* An earlier proposal can absorb every private row. Do not
             * turn this slot into a duplicate of another selected cube. */
            bool live = live_private > 0;
            for (int word = 0; word < on_words; ++word) {
                if (commit_private_rows[word] & ~new_coverage[word]) {
                    live = false;
                    break;
                }
            }
            if (!live) {
                stale++;
                continue;
            }

            update_cover_counts(
                cover_counts,
                on_rows,
                on_words,
                old_coverage,
                new_coverage
            );
            memcpy(
                old_coverage,
                new_coverage,
                (size_t)on_words * sizeof(uint64_t)
            );
            const int *new_pattern = &proposal_patterns[
                (size_t)cube * (size_t)ninputs
            ];
            for (int input = 0; input < ninputs; ++input) {
                solution[
                    (size_t)input * (size_t)cardinality + (size_t)cube
                ] = new_pattern[input];
            }
            reduced++;
        }

        if (!progressive_solution_is_valid_prepared(
            prepared,
            cardinality,
            solution
        )) {
            memcpy(solution, original_solution, solution_values * sizeof(int));
            goto failed;
        }

        const int pass_reduced = reduced - reduced_before_pass;
        if (pass_reduced == 0 ||
            pass_reduced < POLISH_MIN_RELATIVE_YIELD * previous_pass_reduced) {
            break;
        }
        previous_pass_reduced = pass_reduced;
    }

    int literals_after = 0;
    for (size_t value = 0; value < solution_values; ++value) {
        literals_after += solution[value] != 0;
    }
    if (stats) {
        stats->passes = passes;
        if (pairs) {
            stats->pairs_examined = examined;
            stats->pairs_replaced = reduced;
        } else {
            stats->cubes_examined = examined;
            stats->cubes_reduced = reduced;
        }
        stats->proposals = proposals;
        stats->stale_proposals = stale;
        stats->threads_used = threads;
        stats->literals_before = literals_before;
        stats->literals_after = literals_after;
        stats->search_nodes = nodes;
        stats->allocated_bytes =
            (uint64_t)base_allocated_bytes + (uint64_t)active_list_bytes;
        stats->active_list_bytes = (uint64_t)active_list_bytes;
        stats->node_limit_reached = limit_reached;
        stats->active_lists_used = use_active_lists;
        stats->seconds = polish_monotonic_seconds() - started;
    }

    free(original_solution); free(coverage); free(cover_counts);
    free(proposal_patterns); free(proposal_coverage);
    free(proposal_support); free(proposal_valid);
    free(proposal_limited); free(proposal_nodes);
    free(private_rows); free(masks); free(remaining_stack);
    free(pattern); free(agreement); free(candidate_input);
    free(best_choice); free(current_choice); free(active_stack);
    free(commit_private_rows);
    return true;

failed:
    free(original_solution); free(coverage); free(cover_counts);
    free(proposal_patterns); free(proposal_coverage);
    free(proposal_support); free(proposal_valid);
    free(proposal_limited); free(proposal_nodes);
    free(private_rows); free(masks); free(remaining_stack);
    free(pattern); free(agreement); free(candidate_input);
    free(best_choice); free(current_choice); free(active_stack);
    free(commit_private_rows);
    return false;
}

bool progressive_literal_polish(
    const WeightedMMCSPreparedRows *prepared,
    int cardinality,
    int *solution,
    int requested_threads,
    uint64_t node_limit,
    uint64_t memory_budget_bytes,
    ProgressiveLiteralPolishStats *stats
) {
    return run_polish(false, prepared, cardinality, solution, requested_threads,
                      node_limit, memory_budget_bytes, stats);
}

bool progressive_literal_pair_polish(
    const WeightedMMCSPreparedRows *prepared, int cardinality, int *solution,
    uint64_t work_limit, uint64_t memory_budget_bytes, ProgressiveLiteralPolishStats *stats
) {
    if (!prepared || cardinality < 2 || prepared->off_rows <= 0) {
        if (stats) memset(stats, 0, sizeof(*stats));
        return true;
    }
    return run_polish(true, prepared, cardinality, solution, 1, work_limit,
                      memory_budget_bytes, stats);
}
