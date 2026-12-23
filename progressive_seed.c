/*
    Copyright (c) 2016–2026, Adrian Dusa
    All rights reserved.

    License: Academic Non-Commercial License (see LICENSE file for details).
    SPDX-License-Identifier: LicenseRef-ANCL-AdrianDusa
*/

#include "progressive_seed.h"

#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "progressive_validation.h"

static uint64_t seed_monotonic_nanoseconds(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) return 0;
    return
        (uint64_t)now.tv_sec * UINT64_C(1000000000) +
        (uint64_t)now.tv_nsec;
}

static uint64_t seed_low_bits_mask(int count) {
    if (count <= 0) return 0;
    if (count >= 64) return UINT64_MAX;
    return (UINT64_C(1) << count) - 1u;
}

static bool seed_words_empty(const uint64_t *bits, int words) {
    for (int word = 0; word < words; ++word) {
        if (bits[word] != 0) return false;
    }
    return true;
}

static uint64_t seed_column_word(
    const uint64_t *columns,
    int column_words,
    int vertex,
    int word,
    bool complement,
    int row_count
) {
    uint64_t values = columns[
        (size_t)vertex * (size_t)column_words + (size_t)word
    ];
    if (complement) values = ~values;
    int remaining = row_count - word * 64;
    if (remaining < 64) values &= seed_low_bits_mask(remaining);
    return values;
}

static bool seed_pattern_covers_row(
    const int *pattern,
    const int *row,
    int ninputs
) {
    for (int input = 0; input < ninputs; ++input) {
        if (pattern[input] != 0 && pattern[input] != row[input]) {
            return false;
        }
    }
    return true;
}

bool progressive_seed_pattern_is_valid(
    const PIstorage *pi,
    int ninputs,
    const int *pattern
) {
    if (
        !pi ||
        !pattern ||
        ninputs <= 0 ||
        pi->ON_minterms <= 0 ||
        pi->OFF_minterms <= 0 ||
        !pi->ON_set ||
        !pi->OFF_set
    ) {
        return false;
    }
    bool covers_on = false;
    for (int row = 0; row < pi->ON_minterms; ++row) {
        if (seed_pattern_covers_row(
            pattern,
            &pi->ON_set[(size_t)row * (size_t)ninputs],
            ninputs
        )) {
            covers_on = true;
            break;
        }
    }
    if (!covers_on) return false;
    for (int row = 0; row < pi->OFF_minterms; ++row) {
        if (seed_pattern_covers_row(
            pattern,
            &pi->OFF_set[(size_t)row * (size_t)ninputs],
            ninputs
        )) {
            return false;
        }
    }
    return true;
}

bool progressive_seed_pattern_is_prime(
    const PIstorage *pi,
    int ninputs,
    const int *pattern
) {
    if (!progressive_seed_pattern_is_valid(pi, ninputs, pattern)) {
        return false;
    }
    int relaxed[ninputs];
    memcpy(relaxed, pattern, (size_t)ninputs * sizeof(int));
    for (int input = 0; input < ninputs; ++input) {
        if (relaxed[input] == 0) continue;
        int value = relaxed[input];
        relaxed[input] = 0;
        bool still_valid = progressive_seed_pattern_is_valid(
            pi,
            ninputs,
            relaxed
        );
        relaxed[input] = value;
        if (still_valid) return false;
    }
    return true;
}

bool progressive_seed_cover_is_valid(
    const PIstorage *pi,
    int ninputs,
    const ProgressiveSeedResult *result
) {
    if (
        !pi ||
        !result ||
        ninputs <= 0 ||
        result->cardinality <= 0 ||
        result->ninputs != ninputs ||
        !result->patterns
    ) {
        return false;
    }
    for (int row = 0; row < pi->ON_minterms; ++row) {
        const int *on = &pi->ON_set[(size_t)row * (size_t)ninputs];
        bool covered = false;
        for (int cube = 0; cube < result->cardinality; ++cube) {
            if (seed_pattern_covers_row(
                &result->patterns[(size_t)cube * (size_t)ninputs],
                on,
                ninputs
            )) {
                covered = true;
                break;
            }
        }
        if (!covered) return false;
    }
    for (int cube = 0; cube < result->cardinality; ++cube) {
        if (!progressive_seed_pattern_is_valid(
            pi,
            ninputs,
            &result->patterns[(size_t)cube * (size_t)ninputs]
        )) {
            return false;
        }
    }
    return true;
}

static bool seed_columns_have_match(
    const uint64_t *columns, int words, int rows,
    const int *pattern, const int *vertices, int support, int omitted
) {
    for (int word = 0; word < words; ++word) {
        uint64_t matching = seed_low_bits_mask(rows - word * 64);
        for (int literal = 0; literal < support; ++literal) {
            if (literal == omitted) continue;
            int vertex = vertices[literal];
            matching &= seed_column_word(
                columns, words, vertex, word, pattern[vertex] == 1, rows
            );
            if (matching == 0) break;
        }
        if (matching != 0) return true;
    }
    return false;
}

/* The builder already owns exact packed ON/OFF columns. Reuse them for the
 * same per-cube validity and every-literal primality checks; the exported
 * scalar validator remains an independent check for callers and tests. */
static bool seed_pattern_is_prime_columns(
    int ninputs, int on_rows, int off_rows, int on_words, int off_words,
    const uint64_t *on_columns, const uint64_t *off_columns,
    const int *pattern, int *vertices
) {
    int support = 0;
    for (int vertex = 0; vertex < ninputs; ++vertex) {
        if (pattern[vertex] != 0) vertices[support++] = vertex;
    }
    if (!seed_columns_have_match(
        on_columns, on_words, on_rows, pattern, vertices, support, -1
    ) || seed_columns_have_match(
        off_columns, off_words, off_rows, pattern, vertices, support, -1
    )) return false;
    for (int literal = 0; literal < support; ++literal) {
        /* Relaxation retains the already verified ON match. It is valid
         * exactly when it still has no OFF match. */
        if (!seed_columns_have_match(
            off_columns, off_words, off_rows, pattern, vertices, support, literal
        )) return false;
    }
    return true;
}

static bool seed_add_size(
    uint64_t *total,
    uint64_t count,
    uint64_t width
) {
    if (width > 0 && count > UINT64_MAX / width) return false;
    uint64_t bytes = count * width;
    if (*total > UINT64_MAX - bytes) return false;
    *total += bytes;
    return true;
}

static bool seed_next_combination(
    int *indices,
    int count,
    int ninputs
) {
    for (int index = count - 1; index >= 0; --index) {
        int limit = ninputs - count + index;
        if (indices[index] >= limit) continue;
        indices[index]++;
        for (int next = index + 1; next < count; ++next) {
            indices[next] = indices[next - 1] + 1;
        }
        return true;
    }
    return false;
}

typedef struct {
    const PIChartView *retained;
    uint64_t *best;
    uint64_t work, tie_work;
    ProgressiveSeedTies *ties;
} ShortColumn;

static bool seed_has_coverage(const PIChartView *chart, const uint64_t *mask) {
    for (int c = 0; c < chart->cols; ++c)
        if (!memcmp(chart->bits + (size_t)c * chart->words, mask,
                    (size_t)chart->words * sizeof(uint64_t))) return true;
    return false;
}

/* Only break exact ties. If we cannot afford both membership checks,
 * preserve the seed routine's stable input order. */
static bool prefer_new_coverage(ShortColumn *column, const uint64_t *candidate) {
    if (!column || !column->retained) return false;
    const PIChartView *chart = column->retained;
    const uint64_t scans = 2ULL * chart->cols * chart->words;
    if (scans > column->work) return false;
    column->work -= scans;
    return seed_has_coverage(chart, column->best) && !seed_has_coverage(chart, candidate);
}

/* A narrower ON mask can complete a better combination. Keep alternatives
 * from the same minimum support level, discarding those already covered by
 * a column of no greater cost. The mask losing the tie may be the previous
 * winner (selected) or the current combination (indices). */
static void keep_tied_separator(
    ShortColumn *column, const int *anchor, int width, int support,
    const uint64_t *mask, const unsigned char *selected, const int *indices
) {
    ProgressiveSeedTies *ties = column->ties;
    if (!ties || ties->count == ties->capacity) return;
    const PIChartView *chart = column->retained;
    const int words = chart->words;
    /* Include the later merge into the expanded chart in this charge. */
    const uint64_t checks = (2ULL * chart->cols + chart->rows +
                             ties->capacity + ties->count) * words + 3ULL * width;
    if (checks > column->tie_work) return;
    column->tie_work -= checks;
    for (int i = 0; i < chart->cols; ++i) {
        if (ties->retained_costs[i] > support) continue;
        const uint64_t *other = chart->bits + (size_t)i * words;
        int w = 0;
        while (w < words && !(mask[w] & ~other[w])) ++w;
        if (w == words) return;
    }
    for (int i = 0; i < ties->count; ++i)
        if (!memcmp(mask, ties->coverage + (size_t)i * words, (size_t)words * sizeof(uint64_t)))
            return;

    int *pattern = ties->patterns + (size_t)ties->count * width;
    if (selected) {
        for (int i = 0; i < width; ++i) pattern[i] = selected[i] ? anchor[i] : 0;
    } else {
        memset(pattern, 0, (size_t)width * sizeof(int));
        for (int i = 0; i < support; ++i) pattern[indices[i]] = anchor[indices[i]];
    }
    memcpy(ties->coverage + (size_t)ties->count * words, mask, (size_t)words * sizeof(uint64_t));
    ++ties->count;
}

static bool seed_find_bounded_separator(
    const int *anchor_row,
    const unsigned char *polarity,
    int ninputs,
    int max_support,
    int on_rows,
    int off_rows,
    int on_words,
    int off_words,
    const uint64_t *on_columns,
    const uint64_t *off_columns,
    const uint64_t *uncovered,
    uint64_t *blocked,
    uint64_t *candidate_coverage,
    unsigned char *selected,
    int *indices,
    int *selected_count,
    ShortColumn *column
) {
    if (selected_count) *selected_count = 0;
    if (
        !anchor_row ||
        ninputs <= 0 ||
        max_support <= 0 ||
        max_support > ninputs ||
        on_rows <= 0 ||
        off_rows <= 0 ||
        on_words <= 0 ||
        off_words <= 0 ||
        !on_columns ||
        !off_columns ||
        !blocked ||
        !candidate_coverage ||
        !selected ||
        !indices ||
        !selected_count
    ) {
        return false;
    }

    for (int support = 1; support <= max_support; ++support) {
        for (int index = 0; index < support; ++index) {
            indices[index] = index;
        }
        bool found = false;
        uint64_t best_uncovered = 0;
        do {
            /* Bounded repair and tied short columns must respect the
             * same verified directions as the initial greedy product. */
            if (polarity) {
                int i = 0;
                while (i < support && anchor_row[indices[i]] == polarity[indices[i]]) ++i;
                if (i < support) continue;
            }
            memset(blocked, 0, (size_t)off_words * sizeof(uint64_t));
            for (int literal = 0; literal < support; ++literal) {
                int vertex = indices[literal];
                bool complement = anchor_row[vertex] == 2;
                for (int word = 0; word < off_words; ++word) {
                    blocked[word] |= seed_column_word(
                        off_columns,
                        off_words,
                        vertex,
                        word,
                        complement,
                        off_rows
                    );
                }
            }
            bool valid = true;
            for (int word = 0; word < off_words; ++word) {
                int remaining_rows = off_rows - word * 64;
                uint64_t full = seed_low_bits_mask(remaining_rows);
                if ((blocked[word] & full) != full) {
                    valid = false;
                    break;
                }
            }
            if (!valid) continue;

            for (int word = 0; word < on_words; ++word) {
                candidate_coverage[word] = seed_low_bits_mask(
                    on_rows - word * 64
                );
            }
            for (int literal = 0; literal < support; ++literal) {
                int vertex = indices[literal];
                bool complement = anchor_row[vertex] == 1;
                for (int word = 0; word < on_words; ++word) {
                    candidate_coverage[word] &= seed_column_word(
                        on_columns,
                        on_words,
                        vertex,
                        word,
                        complement,
                        on_rows
                    );
                }
            }
            uint64_t newly_covered = 0;
            for (int word = 0; word < on_words; ++word) {
                newly_covered += (uint64_t)__builtin_popcountll(
                    candidate_coverage[word] & (uncovered ? uncovered[word] : UINT64_MAX)
                );
            }
            const bool better = !found || newly_covered > best_uncovered ||
                (newly_covered == best_uncovered && prefer_new_coverage(column, candidate_coverage));
            if (found && column && column->ties)
                keep_tied_separator(column, anchor_row, ninputs, support,
                                    better ? column->best : candidate_coverage,
                                    better ? selected : NULL, indices);
            if (better) {
                memset(selected, 0, (size_t)ninputs);
                for (int literal = 0; literal < support; ++literal) {
                    selected[indices[literal]] = 1;
                }
                if (column)
                    memcpy(column->best, candidate_coverage, (size_t)on_words * sizeof(uint64_t));
                best_uncovered = newly_covered;
                found = true;
            }
        } while (seed_next_combination(indices, support, ninputs));
        if (found) {
            *selected_count = support;
            return true;
        }
    }
    return false;
}

/* Budget complete support levels across all anchors. The work estimate
 * includes the OFF exclusion and ON coverage scans for every combination.
 * Charge before advancing so the last level has the same tie rules for
 * every row and a large binomial coefficient cannot overflow. */
int progressive_seed_short_columns_with_ties(
    const PIstorage *pi, const WeightedMMCSPreparedRows *prepared,
    const PIChartView *retained, int max_support, uint64_t work, size_t memory,
    int *patterns, uint64_t *coverage, int *depth, ProgressiveSeedTies *ties
) {
    if (ties) ties->count = 0;
    if (!depth) return 0;
    *depth = 0;
    if (!pi || !pi->ON_set || !prepared || !patterns || !coverage ||
        !prepared->on_columns || !prepared->off_columns) return 0;
    const int width = prepared->ninputs;
    const int rows = prepared->on_rows, off = prepared->off_rows;
    const int ow = prepared->on_column_words, fw = prepared->off_column_words;
    if (width < 1 || rows < 1 || off < 1 || max_support < 0 ||
        rows != pi->ON_minterms || off != pi->OFF_minterms ||
        ow != 1 + (rows - 1) / 64 || fw != 1 + (off - 1) / 64) return 0;

    if (retained && (!retained->bits || retained->cols <= 0 || retained->cov_bits != 64 ||
                     retained->rows != rows || retained->words != ow)) return 0;
    enum { limit = 5 };
    int indices[limit];
    uint64_t combinations = 1, per_row = work / rows;
    for (int k = 1; k <= limit && k <= width && (!max_support || k <= max_support); ++k) {
        if (combinations > UINT64_MAX / (width - k + 1)) break;
        combinations = combinations * (width - k + 1) / k;
        const uint64_t scans = (uint64_t)(k + 2) * (ow + fw);
        if (combinations > per_row / scans) break;
        per_row -= combinations * scans;
        *depth = k;
    }
    if (!*depth || (uint64_t)width + (uint64_t)(ow + fw) * sizeof(uint64_t) > memory)
        return 0;
    unsigned char *selected = malloc((size_t)width);
    uint64_t *scratch = malloc((size_t)(ow + fw) * sizeof(uint64_t));
    ShortColumn column = {.retained = retained, .work = per_row * rows};
    if (ties && retained && ties->capacity > 0 && ties->retained_costs &&
        ties->patterns && ties->coverage) {
        column.ties = ties;
        column.tie_work = column.work / 2;
        column.work -= column.tie_work;
    }
    int count = 0;
    if (selected && scratch) {
        for (int r = 0; r < rows; ++r) {
            const int *anchor = pi->ON_set + (size_t)r * width;
            int support;
            column.best = coverage + (size_t)count * ow;
            if (!seed_find_bounded_separator(
                    anchor, prepared->polarity, width, *depth, rows, off, ow, fw,
                    prepared->on_columns, prepared->off_columns, NULL,
                    scratch, scratch + fw, selected, indices, &support, &column)) continue;
            int *pattern = patterns + (size_t)count * width;
            for (int i = 0; i < width; ++i) pattern[i] = selected[i] ? anchor[i] : 0;
            ++count;
        }
    }
    free(scratch);
    free(selected);
    return count;
}

int progressive_seed_short_columns(
    const PIstorage *pi, const WeightedMMCSPreparedRows *prepared,
    const PIChartView *retained, int max_support, uint64_t work, size_t memory,
    int *patterns, uint64_t *coverage, int *depth
) {
    return progressive_seed_short_columns_with_ties(pi, prepared, retained, max_support,
                                                    work, memory, patterns, coverage, depth, NULL);
}

static ProgressiveSeedStatus seed_build(
    const PIstorage *pi,
    const WeightedMMCSPreparedRows *prepared,
    int ninputs,
    bool enable_greedy,
    int max_support,
    uint64_t memory_budget_bytes,
    ProgressiveSeedResult *result
) {
    if (result) memset(result, 0, sizeof(*result));
    if (
        !pi ||
        !result ||
        ninputs <= 0 ||
        max_support < 0 ||
        max_support > ninputs ||
        pi->ON_minterms <= 0 ||
        pi->OFF_minterms <= 0 ||
        !pi->ON_set ||
        !pi->OFF_set
    ) {
        return PROGRESSIVE_SEED_INVALID;
    }

    const int on_rows = pi->ON_minterms;
    const int off_rows = pi->OFF_minterms;
    const int on_words = (on_rows + 63) / 64;
    const int off_words = (off_rows + 63) / 64;
    if (prepared && (
        prepared->ninputs != ninputs || prepared->on_rows != on_rows ||
        prepared->off_rows != off_rows || prepared->on_column_words != on_words ||
        prepared->off_column_words != off_words || !prepared->on_columns ||
        !prepared->off_columns
    )) return PROGRESSIVE_SEED_INVALID;
    uint64_t required_bytes = 0;
    if (
        !seed_add_size(
            &required_bytes,
            (uint64_t)on_rows * (uint64_t)ninputs,
            sizeof(int)
        ) ||
        !seed_add_size(
            &required_bytes,
            prepared ? 0 : (uint64_t)ninputs * (uint64_t)on_words,
            sizeof(uint64_t)
        ) ||
        !seed_add_size(
            &required_bytes,
            prepared ? 0 : (uint64_t)ninputs * (uint64_t)off_words,
            sizeof(uint64_t)
        ) ||
        !seed_add_size(&required_bytes, (uint64_t)on_words, sizeof(uint64_t)) ||
        !seed_add_size(&required_bytes, (uint64_t)on_words, sizeof(uint64_t)) ||
        !seed_add_size(
            &required_bytes,
            (uint64_t)off_words * 2u,
            sizeof(uint64_t)
        ) ||
        !seed_add_size(&required_bytes, (uint64_t)ninputs, sizeof(unsigned char)) ||
        !seed_add_size(&required_bytes, (uint64_t)ninputs, sizeof(int))
    ) {
        return PROGRESSIVE_SEED_OUT_OF_MEMORY;
    }
    if (
        memory_budget_bytes > 0 &&
        required_bytes > memory_budget_bytes
    ) {
        return PROGRESSIVE_SEED_OUT_OF_MEMORY;
    }

    int *patterns = (int *)malloc(
        (size_t)on_rows * (size_t)ninputs * sizeof(int)
    );
    uint64_t *owned_on_columns = prepared ? NULL : (uint64_t *)calloc(
        (size_t)ninputs * (size_t)on_words, sizeof(uint64_t)
    );
    uint64_t *owned_off_columns = prepared ? NULL : (uint64_t *)calloc(
        (size_t)ninputs * (size_t)off_words, sizeof(uint64_t)
    );
    const uint64_t *on_columns = prepared ? prepared->on_columns : owned_on_columns;
    const uint64_t *off_columns = prepared ? prepared->off_columns : owned_off_columns;
    uint64_t *uncovered = (uint64_t *)malloc(
        (size_t)on_words * sizeof(uint64_t)
    );
    uint64_t *candidate_coverage = (uint64_t *)malloc(
        (size_t)on_words * sizeof(uint64_t)
    );
    uint64_t *remaining = (uint64_t *)malloc(
        (size_t)off_words * sizeof(uint64_t)
    );
    uint64_t *blocked = (uint64_t *)malloc(
        (size_t)off_words * sizeof(uint64_t)
    );
    unsigned char *selected = (unsigned char *)calloc(
        (size_t)ninputs,
        sizeof(unsigned char)
    );
    int *selection_order = (int *)malloc(
        (size_t)ninputs * sizeof(int)
    );
    uint64_t *greedy_coverage = NULL;
    if (
        !patterns ||
        !on_columns ||
        !off_columns ||
        !uncovered ||
        !candidate_coverage ||
        !remaining ||
        !blocked ||
        !selected ||
        !selection_order
    ) {
        free(patterns);
        free(owned_on_columns);
        free(owned_off_columns);
        free(uncovered);
        free(candidate_coverage);
        free(remaining);
        free(blocked);
        free(selected);
        free(selection_order);
        return PROGRESSIVE_SEED_OUT_OF_MEMORY;
    }

    if (!prepared) {
        for (int row = 0; row < on_rows; ++row) {
            for (int input = 0; input < ninputs; ++input) {
                int value = pi->ON_set[
                    (size_t)row * (size_t)ninputs + (size_t)input
                ];
                if (value < 1 || value > 2) goto INVALID;
                if (value == 2) {
                    owned_on_columns[
                        (size_t)input * (size_t)on_words +
                        (size_t)(row / 64)
                    ] |= UINT64_C(1) << (row % 64);
                }
            }
        }
        for (int row = 0; row < off_rows; ++row) {
            for (int input = 0; input < ninputs; ++input) {
                int value = pi->OFF_set[
                    (size_t)row * (size_t)ninputs + (size_t)input
                ];
                if (value < 1 || value > 2) goto INVALID;
                if (value == 2) {
                    owned_off_columns[
                        (size_t)input * (size_t)off_words +
                        (size_t)(row / 64)
                    ] |= UINT64_C(1) << (row % 64);
                }
            }
        }

    }

    for (int word = 0; word < on_words; ++word) {
        int remaining_rows = on_rows - word * 64;
        uncovered[word] = seed_low_bits_mask(remaining_rows);
    }

    uint64_t started = seed_monotonic_nanoseconds();
    int greedy_capacity = 0;
    int cardinality = 0;
    int greedy_cubes = 0;
    int literal_count = 0;
    bool memory_exhausted = false;

    if (!enable_greedy) goto GREEDY_FINISHED;
    while (!seed_words_empty(uncovered, on_words)) {
#ifdef CCUBES_ADAPTIVE_PROTOTYPE
        extern bool ipc_prototype_cancelled(void);
        if (ipc_prototype_cancelled()) goto INVALID;
#endif
        int anchor = -1;
        for (int word = 0; word < on_words && anchor < 0; ++word) {
            if (uncovered[word] != 0) {
                anchor = word * 64 + __builtin_ctzll(uncovered[word]);
            }
        }
        if (anchor < 0 || anchor >= on_rows) goto INVALID;
        const int *anchor_row = &pi->ON_set[
            (size_t)anchor * (size_t)ninputs
        ];

        for (int word = 0; word < off_words; ++word) {
            int remaining_rows = off_rows - word * 64;
            remaining[word] = seed_low_bits_mask(remaining_rows);
        }
        memset(selected, 0, (size_t)ninputs * sizeof(unsigned char));
        int selected_count = 0;

        while (!seed_words_empty(remaining, off_words)) {
            int best_vertex = -1;
            uint64_t best_hits = 0;
            for (int vertex = 0; vertex < ninputs; ++vertex) {
                if (selected[vertex]) continue;
                if (prepared && prepared->polarity &&
                    anchor_row[vertex] != prepared->polarity[vertex]) continue;
                bool complement = anchor_row[vertex] == 2;
                uint64_t hits = 0;
                if (selected_count == 0 && prepared && prepared->off_one_counts) {
                    uint64_t ones = prepared->off_one_counts[vertex];
                    hits = complement ? (uint64_t)off_rows - ones : ones;
                } else {
                    for (int word = 0; word < off_words; ++word) {
                        hits += (uint64_t)__builtin_popcountll(
                            remaining[word] &
                            seed_column_word(
                                off_columns,
                                off_words,
                                vertex,
                                word,
                                complement,
                                off_rows
                            )
                        );
                    }
                }
                if (
                    hits > best_hits ||
                    (
                        hits == best_hits &&
                        hits > 0 &&
                        (best_vertex < 0 || vertex < best_vertex)
                    )
                ) {
                    best_hits = hits;
                    best_vertex = vertex;
                }
            }
            if (best_vertex < 0 || best_hits == 0) goto INVALID;
            selected[best_vertex] = 1;
            selection_order[selected_count++] = best_vertex;
            bool complement = anchor_row[best_vertex] == 2;
            for (int word = 0; word < off_words; ++word) {
                remaining[word] &= ~seed_column_word(
                    off_columns,
                    off_words,
                    best_vertex,
                    word,
                    complement,
                    off_rows
                );
            }
        }

        for (int index = selected_count - 1; index >= 0; --index) {
            int removed = selection_order[index];
            memset(blocked, 0, (size_t)off_words * sizeof(uint64_t));
            for (int other = 0; other < selected_count; ++other) {
                int vertex = selection_order[other];
                if (vertex == removed || !selected[vertex]) continue;
                bool complement = anchor_row[vertex] == 2;
                for (int word = 0; word < off_words; ++word) {
                    blocked[word] |= seed_column_word(
                        off_columns,
                        off_words,
                        vertex,
                        word,
                        complement,
                        off_rows
                    );
                }
            }
            bool all_blocked = true;
            for (int word = 0; word < off_words; ++word) {
                int remaining_rows = off_rows - word * 64;
                uint64_t full = seed_low_bits_mask(remaining_rows);
                if ((blocked[word] & full) != full) {
                    all_blocked = false;
                    break;
                }
            }
            if (all_blocked) selected[removed] = 0;
        }

        int bounded_support = 0;
        for (int vertex = 0; vertex < ninputs; ++vertex) {
            bounded_support += selected[vertex] != 0;
        }
        if (
            max_support > 0 &&
            bounded_support > max_support &&
            !seed_find_bounded_separator(
                anchor_row,
                prepared ? prepared->polarity : NULL,
                ninputs,
                max_support,
                on_rows,
                off_rows,
                on_words,
                off_words,
                on_columns,
                off_columns,
                uncovered,
                blocked,
                candidate_coverage,
                selected,
                selection_order,
                &bounded_support,
                NULL
            )
        ) {
            goto INVALID;
        }

        if (greedy_cubes == greedy_capacity) {
            int next_capacity = greedy_capacity > 0
                ? greedy_capacity * 2
                : 16;
            if (next_capacity > on_rows) next_capacity = on_rows;
            uint64_t next_coverage_bytes =
                (uint64_t)next_capacity *
                (uint64_t)on_words *
                sizeof(uint64_t);
            uint64_t next_total = required_bytes;
            if (
                next_coverage_bytes > UINT64_MAX - next_total ||
                (
                    memory_budget_bytes > 0 &&
                    next_total + next_coverage_bytes >
                        memory_budget_bytes
                )
            ) {
                memory_exhausted = true;
                break;
            }
            uint64_t *grown = (uint64_t *)realloc(
                greedy_coverage,
                (size_t)next_capacity *
                    (size_t)on_words *
                    sizeof(uint64_t)
            );
            if (!grown) goto OUT_OF_MEMORY;
            greedy_coverage = grown;
            greedy_capacity = next_capacity;
        }

        int *pattern = &patterns[
            (size_t)cardinality * (size_t)ninputs
        ];
        memset(pattern, 0, (size_t)ninputs * sizeof(int));
        int cube_literals = 0;
        for (int vertex = 0; vertex < ninputs; ++vertex) {
            if (selected[vertex]) {
                pattern[vertex] = anchor_row[vertex];
                cube_literals++;
            }
        }
        if (!seed_pattern_is_prime_columns(
            ninputs, on_rows, off_rows, on_words, off_words,
            on_columns, off_columns, pattern, selection_order
        )) {
            goto INVALID;
        }
        if (max_support > 0 && cube_literals > max_support) {
            goto INVALID;
        }

        uint64_t *coverage = &greedy_coverage[
            (size_t)greedy_cubes * (size_t)on_words
        ];
        for (int word = 0; word < on_words; ++word) {
            int remaining_rows = on_rows - word * 64;
            coverage[word] = seed_low_bits_mask(remaining_rows);
        }
        for (int vertex = 0; vertex < ninputs; ++vertex) {
            if (!selected[vertex]) continue;
            bool complement = anchor_row[vertex] == 1;
            for (int word = 0; word < on_words; ++word) {
                coverage[word] &= seed_column_word(
                    on_columns,
                    on_words,
                    vertex,
                    word,
                    complement,
                    on_rows
                );
            }
        }
        for (int word = 0; word < on_words; ++word) {
            uncovered[word] &= ~coverage[word];
        }
        cardinality++;
        greedy_cubes++;
        literal_count += cube_literals;
    }

GREEDY_FINISHED:
    for (int word = 0; word < on_words; ++word) {
        uint64_t rows = uncovered[word];
        while (rows) {
            int bit = __builtin_ctzll(rows);
            rows &= rows - 1;
            int row = word * 64 + bit;
            if (row >= on_rows) goto INVALID;
            if (max_support > 0 && ninputs > max_support) goto INVALID;
            memcpy(
                &patterns[(size_t)cardinality * (size_t)ninputs],
                &pi->ON_set[(size_t)row * (size_t)ninputs],
                (size_t)ninputs * sizeof(int)
            );
            cardinality++;
            literal_count += ninputs;
        }
    }

    result->cardinality = cardinality;
    result->greedy_cubes = greedy_cubes;
    result->fallback_cubes = cardinality - greedy_cubes;
    result->literal_count = literal_count;
    result->ninputs = ninputs;
    result->coverage_words = on_words;
    result->greedy_complete = result->fallback_cubes == 0;
    result->memory_exhausted = memory_exhausted;
    result->elapsed_nanoseconds =
        seed_monotonic_nanoseconds() - started;
    result->allocated_bytes =
        required_bytes +
        (uint64_t)greedy_capacity *
            (uint64_t)on_words *
            sizeof(uint64_t);
    result->patterns = patterns;
    result->greedy_coverage = greedy_coverage;
    uint64_t validation_started = seed_monotonic_nanoseconds();
    bool cover_valid = progressive_row_major_cover_is_valid_columns(
        ninputs,
        on_rows,
        off_rows,
        on_columns,
        off_columns,
        result->cardinality,
        result->patterns
    );
    result->validation_elapsed_nanoseconds =
        seed_monotonic_nanoseconds() - validation_started;
    free(owned_on_columns);
    free(owned_off_columns);
    free(uncovered);
    free(candidate_coverage);
    free(remaining);
    free(blocked);
    free(selected);
    free(selection_order);
    if (!cover_valid) {
        progressive_seed_result_destroy(result);
        return PROGRESSIVE_SEED_INVALID;
    }
    return PROGRESSIVE_SEED_OK;

INVALID:
    free(patterns);
    free(owned_on_columns);
    free(owned_off_columns);
    free(uncovered);
    free(candidate_coverage);
    free(remaining);
    free(blocked);
    free(selected);
    free(selection_order);
    free(greedy_coverage);
    return PROGRESSIVE_SEED_INVALID;

OUT_OF_MEMORY:
    free(patterns);
    free(owned_on_columns);
    free(owned_off_columns);
    free(uncovered);
    free(candidate_coverage);
    free(remaining);
    free(blocked);
    free(selected);
    free(selection_order);
    free(greedy_coverage);
    return PROGRESSIVE_SEED_OUT_OF_MEMORY;
}

ProgressiveSeedStatus progressive_seed_build(
    const PIstorage *pi, int ninputs, bool enable_greedy, int max_support,
    uint64_t memory_budget_bytes, ProgressiveSeedResult *result
) {
    return seed_build(pi, NULL, ninputs, enable_greedy, max_support,
                      memory_budget_bytes, result);
}

ProgressiveSeedStatus progressive_seed_build_prepared(
    const PIstorage *pi, const WeightedMMCSPreparedRows *prepared,
    int ninputs, bool enable_greedy, int max_support,
    uint64_t memory_budget_bytes, ProgressiveSeedResult *result
) {
    if (!prepared) {
        if (result) memset(result, 0, sizeof(*result));
        return PROGRESSIVE_SEED_INVALID;
    }
    return seed_build(pi, prepared, ninputs, enable_greedy, max_support,
                      memory_budget_bytes, result);
}

void progressive_seed_result_destroy(ProgressiveSeedResult *result) {
    if (!result) return;
    free(result->patterns);
    free(result->greedy_coverage);
    memset(result, 0, sizeof(*result));
}
