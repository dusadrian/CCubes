/*
    Copyright (c) 2016–2026, Adrian Dusa
    All rights reserved.

    License: Academic Non-Commercial License (see LICENSE file for details).
    SPDX-License-Identifier: LicenseRef-ANCL-AdrianDusa
*/

#include "certified_stop.h"

/* A plateau may hide a product that yields a smaller cover. Only
 * ask the ordinary generator for complete levels. The diagnostic never
 * inserts a column, changes the incumbent or certifies a minimum. */
#define PLATEAU_SCAN_WORK UINT64_C(131072)
#define PLATEAU_SUPPORT_LIMIT UINT64_C(65536)
#define PLATEAU_ROW_WORK UINT64_C(8388608)

/* Charge all levels since the first equality, even after a gain. Count
 * projection supports and estimate row work independently of the generator.
 * Reconstructing this from the stop counter also works on checkpoint resume. */
static int affordable_level(const PIstorage *pi, int inputs, int first)
{
    uint64_t supports = PLATEAU_SUPPORT_LIMIT, work = PLATEAU_ROW_WORK;
    uint64_t rows = (uint64_t)pi->ON_minterms + pi->OFF_minterms;
    int last = first;
    /* Each literal in a prime needs a different private OFF witness. */
    while (last < inputs && last < pi->OFF_minterms) {
        uint64_t count = nchoosek(inputs, last + 1);
        if (!count || count > supports || count > work / rows / (last + 1)) break;
        supports -= count;
        ++last;
        work -= count * rows * last;
    }
    return last;
}

/* For this decision alone a column can be replaced by any superset
 * of its ON coverage. Keep one copy on ties. Leave the actual PI chart
 * intact, including alternatives for pooling and literal minimization. */
static int maximal_columns(PIChartView chart, int *columns)
{
    int count = 0;
    for (int c = 0; c < chart.cols; ++c) {
        const uint64_t *a = chart.bits + (size_t)c * chart.words;
        bool dominated = false;
        for (int d = 0; d < chart.cols; ++d) {
            if (c == d) continue;
            const uint64_t *b = chart.bits + (size_t)d * chart.words;
            bool strict = false;
            int w = 0;
            for (; w < chart.words; ++w) {
                if (a[w] & ~b[w]) break;
                strict |= a[w] != b[w];
            }
            if (w == chart.words && (strict || d < c)) {
                dominated = true;
                break;
            }
        }
        if (!dominated) columns[count++] = c;
    }
    return count;
}

/* Retain K-2 chart columns. If the uncovered ON rows can share a single
 * product, a K-1 cover exists. Test only agreement and OFF separation.
 * The next ordinary levels still have to generate the prime and solve
 * the chart. Rows shared only by discarded columns are also uncovered. */
static int replacement_level(const PIstorage *pi, int inputs, int level,
                             const int *subset, const int *ids, int *common)
{
    PIChartView chart = pi_chart_view(pi);
    int keep = pi->solmin - 2;
    int fixed = inputs, uncovered = 0;
    for (int r = 0; r < chart.rows; ++r) {
        int t = 0;
        for (; t < keep; ++t) {
            int c = ids[subset[t]];
            if (chart_covers(&chart, c, r)) break;
        }
        if (t < keep) continue;
        const int *point = pi->ON_set + (size_t)r * inputs;
        if (++uncovered == 1) {
            memcpy(common, point, (size_t)inputs * sizeof(*point));
        } else {
            for (int i = 0; i < inputs; ++i) {
                if (common[i] && common[i] != point[i]) {
                    common[i] = 0;
                    --fixed;
                }
            }
            if (fixed <= level) return 0;
        }
    }
    /* A single row already has a column in the current chart. */
    if (uncovered < 2) return 0;
    for (int r = 0; r < pi->OFF_minterms; ++r) {
        const int *off = pi->OFF_set + (size_t)r * inputs;
        int i = 0;
        while (i < inputs && (!common[i] || common[i] == off[i])) ++i;
        if (i == inputs) return 0;
    }
    return fixed < pi->OFF_minterms ? fixed : pi->OFF_minterms;
}

int ordinary_plateau_horizon(const PIstorage *pi, int inputs, int level, int first)
{
    int size = pi->solmin, rows = pi->ON_minterms;
    if (size < 2 || size > rows || size > pi->foundPI || first < 1 ||
        first > level || level >= inputs || level >= pi->OFF_minterms) return 0;
    int limit = affordable_level(pi, inputs, first);
    if (limit <= level) return 0;

    /* Budget a full chart membership scan and both point tables for
     * each subset. If all K-2 subsets are too expensive, restrict the
     * scan to dropping pairs from the selected cover. */
    uint64_t per_subset = (uint64_t)size * rows +
        (uint64_t)inputs * ((uint64_t)rows + pi->OFF_minterms);
    if (per_subset > PLATEAU_SCAN_WORK) return 0;
    int keep = size - 2;
    PIChartView chart = pi_chart_view(pi);
    uint64_t remaining = PLATEAU_SCAN_WORK;
    uint64_t comparisons = (uint64_t)chart.cols * chart.cols;
    bool reduce = keep && chart.cols > size && chart.words > 0 &&
        comparisons <= (remaining - per_subset) / chart.words;
    size_t cells = (size_t)inputs + keep + (reduce ? chart.cols : 0);
    int *scratch = malloc(cells * sizeof(*scratch));
    if (!scratch) return 0;
    int *subset = scratch + inputs;
    int columns = size;
    const int *ids = pi->indices;
    if (reduce) {
        int *maximal = subset + keep;
        int count = maximal_columns(chart, maximal);
        remaining -= comparisons * chart.words;
        uint64_t combinations = nchoosek(count, keep);
        if (combinations && combinations <= remaining / per_subset) {
            ids = maximal;
            columns = count;
        }
    }
    remaining /= per_subset;
    int horizon = 0;
    for (int t = 0; t < keep; ++t) subset[t] = t;
    for (; remaining; --remaining) {
        int bound = replacement_level(pi, inputs, level, subset, ids, scratch);
        if (bound && bound <= limit) {
            horizon = bound;
            break;
        }
        /* Next increasing subset. For K=2 test the empty subset once. */
        int t = keep - 1;
        while (t >= 0 && subset[t] == columns - keep + t) --t;
        if (t < 0) break;
        ++subset[t];
        for (++t; t < keep; ++t) subset[t] = subset[t - 1] + 1;
    }
    free(scratch);
    return horizon;
}

void certified_stop_state_reset(CertifiedStopState *state) {
    if (state) *state = (CertifiedStopState){0};
}

void certified_stop_observe_complete_prime_chart(
    CertifiedStopState *state
) {
    if (state) state->complete_prime_chart = true;
}

bool certified_stop_should_stop(
    const CertifiedStopState *state,
    int cover_size,
    bool boundary_exact
) {
    return state &&
        state->complete_prime_chart &&
        cover_size > 0 &&
        boundary_exact;
}

bool certified_stop_policy_decision(
    const CertifiedStopState *certificate,
    bool certified_mode,
    bool plateau_triggered,
    int level,
    int cover_size,
    bool boundary_exact,
    FILE *stream,
    int output_index
) {
    FILE *output = stream ? stream : stderr;

    /* Every supported output has a nonempty ON set, so one term is optimal. */
    if (cover_size == 1) {
        if (certified_mode) {
            fprintf(
                output,
                "CCUBES_CERTIFICATE output=%d scope=global "
                "method=cardinality-floor status=certified level=%d "
                "cover=%d\n",
                output_index,
                level,
                cover_size
            );
        }
        return true;
    }

    if (certified_mode) {
        bool certified = certified_stop_should_stop(
            certificate,
            cover_size,
            boundary_exact
        );
        fprintf(
            output,
            "CCUBES_CERTIFICATE output=%d scope=global "
            "method=complete-prime-chart status=%s level=%d "
            "cover=%d boundary_exact=%d\n",
            output_index,
            certified ? "certified" : certificate &&
                certificate->complete_prime_chart
                    ? "boundary-unproved"
                    : "enumeration-incomplete",
            level,
            cover_size,
            boundary_exact ? 1 : 0
        );
        return certified;
    }

    return plateau_triggered;
}
