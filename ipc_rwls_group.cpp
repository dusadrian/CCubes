/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <climits>
#include <cstring>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <thread>
#include <system_error>
#include <vector>
#if defined(__GNUC__) && !defined(__clang__)
using std::atomic_uint_fast64_t;
#endif
extern "C" {
#include "ipc_rwls_portfolio.h"
#include "progressive_native_repair.h"
#include "ccubes_threads.h"
}
namespace {
using Words = std::vector<uint64_t>;
using Ids = std::vector<int>;
using Pattern = std::vector<unsigned char>;
using Offers = std::vector<Pattern>;
constexpr uint64_t second = 1000000000;
static uint64_t clock_ns() { return ccubes_monotonic_nanoseconds(); }

struct Group {
    const RwlsPortfolioJob &job;
    int width;
    const uint64_t *on, *off, *coverage;
    const int *patterns;
    ProgressiveNativeFeasibilityJumpOptions options;
    RwlsGroupResult &result;
    RwlsGroupRole role;
    Ids best, near_ids, anchors;
    std::vector<Ids> history;
    std::vector<double> weights;
    Words enlarged;
    Offers extra;
    std::atomic<int> best_size, near_size{INT_MAX};
    std::mutex mutex;
    int hole = -1;
    uint64_t origin;
    bool observing;
    std::atomic<bool> interrupted{false};
    Group(const RwlsPortfolioJob &j, RwlsGroupRole r, const uint64_t *onbits,
          const uint64_t *offbits, const uint64_t *chart, const int *p, const int *start,
          const ProgressiveNativeFeasibilityJumpOptions &o, RwlsGroupResult &res)
        : job(j), width((j.inputs - 1) / 64 + 1), on(onbits), off(offbits), coverage(chart),
          patterns(p), options(o), result(res), role(r), best(start, start + j.start_size),
          best_size(j.start_size), origin(j.local_origin), observing(r == RWLS_GROUP_PRICING) {}

    bool pause() {
        if (!observing || near_size.load() != best_size.load() - 1 ||
            clock_ns() < origin + 2 * second)
            return false;
        interrupted = true;
        return true;
    }
    const uint64_t *mask(int column) const {
        return (enlarged.empty() ? coverage : enlarged.data()) + (size_t)column * job.words;
    }
    void near(const int *s, int n, int row) {
        if (!observing || n >= near_size.load())
            return;
        std::lock_guard<std::mutex> lock(mutex);
        if (n < near_size) {
            near_ids.assign(s, s + n);
            hole = row;
            near_size = n;
        }
    }
    void improved(const int *s, int n) {
        if (n >= best_size.load())
            return;
        std::lock_guard<std::mutex> lock(mutex);
        if (n >= best_size || clock_ns() > options.deadline_nanoseconds)
            return;
        Words hit(job.words);
        for (int i = 0; i < n; i++) {
            if (s[i] < 0 || (size_t)s[i] >= job.columns + extra.size())
                return;
            const auto *m = mask(s[i]);
            for (int w = 0; w < job.words; w++)
                hit[w] |= m[w];
        }
        for (int w = 0; w < job.words; w++) {
            int left = job.rows - w * 64;
            if (hit[w] != (left >= 64 ? UINT64_MAX : (UINT64_C(1) << left) - 1))
                return;
        }
        auto at = clock_ns();
        if (at > options.deadline_nanoseconds)
            return;
        if (observing) {
            history.push_back(best);
            if (history.size() > 8)
                history.erase(history.begin());
        }
        best.assign(s, s + n);
        best_size = n;
        result.best_seconds = (at - origin) / 1e9;
    }
    void recover() {
        ProgressiveNativeMaster m = {};
        m.rows = job.rows;
        m.words = job.words;
        m.count = job.columns + (int)extra.size();
        m.coverage = const_cast<uint64_t *>(enlarged.empty() ? coverage : enlarged.data());
        ProgressiveRWLSObserver observer = {
            this, [](void *g) { return static_cast<Group *>(g)->pause(); },
            [](void *g, const int *s, int n, int h) {
                try {
                    static_cast<Group *>(g)->near(s, n, h);
                } catch (const std::bad_alloc &) {
                }
            },
            [](void *g, const int *s, int n) {
                try {
                    static_cast<Group *>(g)->improved(s, n);
                } catch (const std::bad_alloc &) {
                }
            }};
        options.observer = &observer;
        Ids start = best;
        int *selection = nullptr, k = 0;
        ProgressiveNativeFeasibilityJumpStats stats = {};
        auto status = ccubes_rwls_local_group(&m, (int)start.size(), start.data(), &options,
                                              role == RWLS_GROUP_CURRENT, &selection, &k, &stats);
        if (status == PROGRESSIVE_NATIVE_FEASIBILITY_JUMP_OK) {
            if (selection && k < (int)start.size())
                improved(selection, k);
            result.iterations += stats.iterations;
            result.workers = std::max(result.workers, stats.threads_used);
            result.families = std::max(result.families, stats.logical_family_states);
        }
        free(selection);
    }
    Ids owners(const Ids &ids) const {
        Ids owner(job.rows, -1);
        for (int c : ids)
            for (int w = 0; w < job.words; w++) {
                auto m = mask(c)[w];
                while (m) {
                    int i = 64 * w + __builtin_ctzll(m);
                    owner[i] = owner[i] == -1 ? c : -2;
                    m &= m - 1;
                }
            }
        return owner;
    }
    bool priorities() {
        auto own = owners(near_ids);
        if (hole < 0 || hole >= job.rows || own[hole] != -1 ||
            std::count(own.begin(), own.end(), -1) != 1)
            return false;
        Ids different(job.rows), counts(job.columns);
        history.push_back(best);
        for (const auto &reference : history) {
            auto previous = owners(reference);
            for (int i = 0; i < job.rows; i++)
                different[i] += previous[i] != own[i];
        }
        for (int i : own)
            if (i >= 0)
                counts[i]++;
        weights.assign(job.rows, 0);
        double mass = 0;
        int nowners = 0;
        for (int n : counts)
            nowners += n > 0;
        std::vector<Ids> by(job.columns);
        for (int r = 0; r < job.rows; r++)
            if (own[r] >= 0) {
                weights[r] = (1 + double(different[r]) / history.size()) / counts[own[r]];
                mass += weights[r];
                by[own[r]].push_back(r);
            }
        if (mass > 0)
            for (double &v : weights)
                v *= nowners / mass;
        weights[hole] = 4;
        anchors = {hole};
        auto higher = [&](int a, int b) { return weights[a] > weights[b]; };
        for (auto &v : by)
            std::stable_sort(v.begin(), v.end(), higher);
        for (size_t k = 0;; k++) {
            Ids wave;
            for (int i : near_ids)
                if (k < by[i].size())
                    wave.push_back(by[i][k]);
            if (wave.empty())
                break;
            std::stable_sort(wave.begin(), wave.end(), higher);
            anchors.insert(anchors.end(), wave.begin(), wave.end());
        }
        return true;
    }
    int bit(const uint64_t *row, int b) const { return (row[b / 64] >> (b % 64)) & 1; }
    void geometric(int lane, uint64_t stop, Offers &out, size_t cap) const;
    void native(uint64_t stop, Offers &out, size_t cap) const;
    size_t pricing_capacity() const;
    void price(size_t cap);
    void run() {
        const size_t cap = observing ? pricing_capacity() : 0;
        if (!cap)
            observing = false;
        recover();
        observing = false;
        if (cap && near_size == best_size - 1 &&
            clock_ns() + 7 * second < options.deadline_nanoseconds) {
            try {
                if (priorities()) {
                    result.priced = 1;
                    price(cap);
                }
            } catch (const std::bad_alloc &) {
            } catch (const std::system_error &) {
            }
        }
        if (interrupted && clock_ns() + 10000000 < options.deadline_nanoseconds) {
            if (!extra.empty())
                options.cardinality_lower_bound = 0;
            recover();
        }
        if (best.size() >= (size_t)job.start_size)
            return;
        size_t n = best.size() * job.inputs;
        int *p = (int *)calloc(n, sizeof(int));
        if (!p)
            return;
        for (size_t i = 0; i < best.size(); i++) {
            int c = best[i];
            int *dst = p + i * job.inputs;
            if (c < job.columns)
                memcpy(dst, patterns + (size_t)c * job.inputs, sizeof(int) * job.inputs);
            else
                std::copy(extra[c - job.columns].begin(), extra[c - job.columns].end(), dst);
        }
        result.patterns = p;
        result.size = (int)best.size();
    }
};

// A mask is legal at an anchor iff it distinguishes the anchor from every OFF
// point. Only inclusion-minimal difference sets are needed for these tests.
void Group::geometric(int lane, uint64_t stop, Offers &out, size_t cap) const {
    std::mt19937_64 rng(options.seed * 13331 + lane + 1);
    std::uniform_real_distribution<double> uniform(0, 1);
    for (size_t idx = lane; idx < anchors.size() && clock_ns() < stop && out.size() < cap;
         idx += 3) {
        int a = anchors[idx];
        const uint64_t *point = on + (size_t)a * width;
        std::vector<Ids> by_distance(job.inputs + 1);
        Words differences((size_t)job.off_rows * width);
        for (int r = 0; r < job.off_rows; r++) {
            int distance = 0;
            for (int w = 0; w < width; w++) {
                size_t off_index = (size_t)r * width + w;
                differences[off_index] = point[w] ^ off[off_index];
                distance += __builtin_popcountll(differences[off_index]);
            }
            by_distance[distance].push_back(r);
        }
        Ids edges;
        for (auto &bucket : by_distance)
            for (int r : bucket) {
                if ((r % 64) == 0 && clock_ns() >= stop)
                    return;
                const auto *d = differences.data() + (size_t)r * width;
                bool minimal = true;
                for (int e : edges) {
                    const auto *smaller = differences.data() + (size_t)e * width;
                    int w = 0;
                    while (w < width && !(smaller[w] & ~d[w]))
                        w++;
                    if (w == width) {
                        minimal = false;
                        break;
                    }
                }
                if (minimal)
                    edges.push_back(r);
            }
        auto legal = [&](const Words &m) {
            for (int e : edges) {
                const auto *d = differences.data() + (size_t)e * width;
                int w = 0;
                while (w < width && !(d[w] & m[w]))
                    w++;
                if (w == width)
                    return false;
            }
            return true;
        };
        Ids neighbors;
        Words trial(width);
        for (int r = 0; r < job.rows; r++) {
            if ((r & 63) == 0 && clock_ns() >= stop)
                return;
            for (int w = 0; w < width; w++)
                trial[w] = ~(point[w] ^ on[(size_t)r * width + w]);
            if (legal(trial))
                neighbors.push_back(r);
        }
        if (neighbors.empty())
            continue;
        for (int t = 0; t < 12 && clock_ns() < stop && out.size() < cap; t++) {
            const auto *pivot =
                t % 3 ? point : on + (size_t)neighbors[rng() % neighbors.size()] * width;
            std::vector<std::pair<double, int>> order;
            for (int r : neighbors) {
                int distance = 0;
                for (int w = 0; w < width; w++)
                    distance += __builtin_popcountll(pivot[w] ^ on[(size_t)r * width + w]);
                double key = -std::log(std::max(1e-15, uniform(rng))) / (.15 + weights[r] * 12);
                if (t % 3 != 1)
                    key *= std::exp(std::min(600., distance * (t % 3 == 0 ? .16 : .28)));
                order.emplace_back(key, r);
            }
            std::sort(order.begin(), order.end());
            Words m(width, UINT64_MAX);
            for (const auto &q : order) {
                for (int w = 0; w < width; w++)
                    trial[w] = m[w] & ~(point[w] ^ on[(size_t)q.second * width + w]);
                if (legal(trial))
                    m = trial;
            }
            Ids permutation(job.inputs);
            std::iota(permutation.begin(), permutation.end(), 0);
            std::shuffle(permutation.begin(), permutation.end(), rng);
            for (int b : permutation) {
                trial = m;
                trial[b / 64] &= ~(UINT64_C(1) << (b % 64));
                if (legal(trial))
                    m = trial;
            }
            Pattern p(job.inputs);
            for (int b = 0; b < job.inputs; b++)
                if (bit(m.data(), b))
                    p[b] = 1 + bit(point, b);
            out.push_back(std::move(p));
        }
    }
}

void Group::native(uint64_t stop, Offers &out, size_t cap) const {
    Ids order = anchors;
    std::vector<bool> seen(job.rows);
    for (int i : order)
        seen[i] = true;
    for (int i = 0; i < job.rows; i++)
        if (!seen[i])
            order.push_back(i);
    Ids positive((size_t)job.rows * job.inputs), negative((size_t)job.off_rows * job.inputs);
    std::vector<double> ranked(job.rows);
    for (int r = 0; r < job.rows; r++) {
        ranked[r] = weights[order[r]];
        for (int b = 0; b < job.inputs; b++)
            positive[(size_t)r * job.inputs + b] = 1 + bit(on + (size_t)order[r] * width, b);
    }
    for (int r = 0; r < job.off_rows; r++)
        for (int b = 0; b < job.inputs; b++)
            negative[(size_t)r * job.inputs + b] = 1 + bit(off + (size_t)r * width, b);
    PIstorage pi = {};
    pi.inputs = job.inputs;
    pi.outputs = 1;
    pi.ON_minterms = job.rows;
    pi.OFF_minterms = job.off_rows;
    pi.pichart_words = job.words;
    pi.cov_bits = 64;
    pi.ON_set = positive.data();
    pi.OFF_set = negative.data();
    constexpr int batch_size = 128;
    std::vector<double> values(batch_size);
    Ids anchors_out(batch_size), sizes(batch_size), vertices((size_t)batch_size * job.inputs),
        best_support(job.inputs);
    Words masks((size_t)batch_size * job.words);
    struct Prepared {
        WeightedMMCSPreparedRows data = {};
        ~Prepared() { bounded_mmcs_prepared_rows_destroy(&data); }
    } prepared;
    if (clock_ns() >= stop || !bounded_mmcs_prepare_binary_rows(&pi, job.inputs, &prepared.data))
        return;
    for (size_t k = 0; k < anchors.size() && clock_ns() < stop && out.size() < cap; k++) {
        WeightedMMCSPriceOptions opts = {};
        opts.requested_threads = 1;
        opts.cache_edge_words = true;
        opts.shard_begin = k;
        opts.shard_end = k + 1;
        opts.deadline_nanoseconds = std::min<uint64_t>(stop, clock_ns() + 120000000);
        WeightedMMCSPriceBatch batch = {};
        batch.capacity = batch_size;
        batch.weights = values.data();
        batch.anchors = anchors_out.data();
        batch.support_sizes = sizes.data();
        batch.vertices = vertices.data();
        batch.coverage = masks.data();
        int level = std::min(10, job.inputs);
        if (job.max_support > 0)
            level = std::min(level, job.max_support);
        WeightedMMCSPriceResult stats = {};
        auto st = bounded_mmcs_price_output_batch_prepared(
            &pi, &prepared.data, level, ranked.data(), best_support.data(), &batch, &opts, &stats);
        if (st != WEIGHTED_MMCS_PRICE_OK && st != WEIGHTED_MMCS_PRICE_LIMIT_REACHED)
            return;
        for (int i = 0; i < batch.count && out.size() < cap; i++) {
            Pattern p(job.inputs);
            const auto *v = on + (size_t)order[anchors_out[i]] * width;
            for (int j = 0; j < sizes[i]; j++) {
                int b = vertices[(size_t)i * job.inputs + j];
                p[b] = 1 + bit(v, b);
            }
            out.push_back(std::move(p));
        }
    }
}
size_t Group::pricing_capacity() const {
    // Charge the replicated point matrices, coverage index and three geometric
    // workspaces before deriving a bound on each lane's candidate queue.
    long double fixed = (long double)job.inputs * (job.rows + (double)job.off_rows) * 6 +
                        (long double)job.columns * (job.words * 16.0 + 64) +
                        (long double)job.off_rows * (width * 24.0 + 48) + job.rows * 128.0;
    if (fixed >= job.memory)
        return 0;
    return (size_t)std::min<long double>(32768, (job.memory - fixed) /
                                                    (12. * (job.inputs + 64. + 8. * job.words)));
}
void Group::price(size_t cap) {
    uint64_t stop = std::min(clock_ns() + 3 * second, options.deadline_nanoseconds - 3 * second);
    uint64_t admit = std::min(stop + second, options.deadline_nanoseconds - 2 * second);
    Offers offers[4];
    std::vector<std::thread> generators;
    try {
        for (int lane = 0; lane < 3; lane++)
            generators.emplace_back([&, lane] {
                try {
                    geometric(lane, stop, offers[lane + 1], cap);
                } catch (const std::bad_alloc &) {
                }
            });
        native(stop, offers[0], cap);
    } catch (...) {
        for (auto &t : generators)
            t.join();
        throw;
    }
    for (auto &t : generators)
        t.join();
    std::set<Words> masks;
    for (int c = 0; c < job.columns; c++) {
        const auto *m = coverage + (size_t)c * job.words;
        masks.emplace(m, m + job.words);
    }
    std::set<Pattern> tried;
    size_t longest = 0;
    for (auto &v : offers)
        longest = std::max(longest, v.size());
    Words ones(width), zeros(width);
    for (size_t i = 0; i < longest && clock_ns() < admit && extra.size() < 4096; i++)
        for (auto &v : offers) {
            if (extra.size() >= 4096 || i >= v.size() || !tried.insert(v[i]).second)
                continue;
            const Pattern &p = v[i];
            std::fill(ones.begin(), ones.end(), 0);
            std::fill(zeros.begin(), zeros.end(), 0);
            int support = 0;
            for (int b = 0; b < job.inputs; b++)
                if (p[b]) {
                    (p[b] == 2 ? ones : zeros)[b / 64] |= UINT64_C(1) << (b % 64);
                    support++;
                }
            if (job.max_support > 0 && support > job.max_support)
                continue;
            auto matches = [&](const uint64_t *point) {
                for (int w = 0; w < width; w++)
                    if ((ones[w] & ~point[w]) | (zeros[w] & point[w]))
                        return false;
                return true;
            };
            int r = 0;
            while (r < job.off_rows && !matches(off + (size_t)r * width))
                r++;
            if (r < job.off_rows)
                continue;
            Words m(job.words);
            for (int y = 0; y < job.rows; y++)
                if (matches(on + (size_t)y * width))
                    m[y / 64] |= UINT64_C(1) << (y % 64);
            if (!masks.insert(m).second ||
                std::none_of(m.begin(), m.end(), [](uint64_t v) { return v != 0; }))
                continue;
            if (enlarged.empty())
                enlarged.assign(coverage, coverage + (size_t)job.columns * job.words);
            extra.push_back(p);
            try {
                enlarged.insert(enlarged.end(), m.begin(), m.end());
            } catch (const std::bad_alloc &) {
                extra.pop_back();
                throw;
            }
        }
    result.added = (int)extra.size();
}
} // namespace

/* Keep chart storage shared. Each call constructs and solves a private
 * neighborhood of the common incumbent, without modifying the retained pool. */
static void run_repair_group(const RwlsPortfolioJob &job, int ordinal,
                             const uint64_t *coverage, const int *patterns, const int *start,
                             uint64_t deadline, RwlsGroupResult &result) {
    ccubes_limit_current_thread(RWLS_GROUP_WORKERS);
    ProgressiveNativeMaster master{};
    master.rows = job.rows;
    master.words = job.words;
    master.ninputs = job.inputs;
    master.max_support = job.max_support;
    master.count = job.columns;
    master.capacity = job.columns;
    master.coverage = const_cast<uint64_t *>(coverage);
    master.patterns = const_cast<int *>(patterns);
    int width = progressive_native_repair_next_destroy_count(job.start_size, 0);
    const bool small = result.role == RWLS_GROUP_REPAIR_SMALL;
    if (small)
        width = std::max(2, width / 2);
    int best_size = job.start_size;
    int64_t best_literals = job.start_literals;
    constexpr int attempts = 4;
    for (int attempt = 0; attempt < attempts; ++attempt) {
        const auto now = clock_ns();
        if (now >= deadline)
            break;
        const auto attempt_deadline = now + (deadline - now) / (attempts - attempt);
        ProgressiveNativeRepairPlan plan{};
        if (!progressive_native_repair_prepare_columns(
                &master, job.start_size, start, nullptr, 1.0, width,
                ordinal + attempt * job.groups, &plan))
            continue;
        result.workers = ccubes_thread_count();
        const uint64_t rows = plan.uncovered_rows;
        // Account for the dense worst case of the compact chart and the two incidence arrays.
        const bool fits_memory = rows <= job.memory / 16 / job.columns;
        const bool eligible = (!small || rows <= 1024) &&
            fits_memory && clock_ns() < attempt_deadline;
        int *ids = nullptr;
        int size = 0;
        ProgressiveNativeRepairStats stats{};
        bool solved = false;
        if (eligible) {
            ++result.repair_attempts;
            solved = progressive_native_repair_solve(
                &master, &plan, &ids, &size, &stats, attempt_deadline);
            if (solved && stats.split_join_proved)
                ++result.repair_proofs;
        }
        progressive_native_repair_destroy(&plan);
        if (!small)
            width = progressive_native_repair_next_destroy_count(job.start_size, width);
        if (solved && size <= best_size) {
            int64_t literals = 0;
            for (int i = 0; i < size; ++i) {
                const int *pattern = patterns + (size_t)ids[i] * job.inputs;
                for (int j = 0; j < job.inputs; ++j)
                    literals += pattern[j] != 0;
            }
            if (size < best_size || literals < best_literals) {
                const size_t length = (size_t)size * job.inputs;
                auto *candidate = static_cast<int *>(malloc(length * sizeof(int)));
                if (candidate) {
                    for (int i = 0; i < size; ++i)
                        memcpy(candidate + (size_t)i * job.inputs,
                               patterns + (size_t)ids[i] * job.inputs, job.inputs * sizeof(int));
                    free(result.patterns);
                    result.patterns = candidate;
                    result.size = best_size = size;
                    best_literals = literals;
                    result.best_seconds = (clock_ns() - job.local_origin) / 1e9;
                }
            }
        }
        free(ids);
    }
}

static void run_group(const RwlsPortfolioJob *j, int id, RwlsGroupRole role, const uint64_t *on,
                      const uint64_t *off, const uint64_t *coverage, const int *patterns,
                      const int *start, const ProgressiveNativeFeasibilityJumpOptions *o,
                      RwlsGroupResult *result) {
    try {
        Group group(*j, role, on, off, coverage, patterns, start, *o, *result);
        group.options.requested_threads = RWLS_GROUP_WORKERS;
        group.options.logical_family_count = 12;
        group.options.seed = j->seed + (uint64_t)id;
        group.options.memory_budget_bytes = j->memory;
        group.run();
    } catch (const std::exception &) {
        // If a group exhausts its local workspace the original incumbent remains feasible.
    }
}

#ifdef __linux__
#include <sched.h>
#ifdef _OPENMP
#include <omp.h>
#endif
static std::vector<int> available_cpus() {
    std::vector<int> cpus;
    cpu_set_t mask;
    if (!sched_getaffinity(0, sizeof(mask), &mask))
        for (int c = 0; c < CPU_SETSIZE; c++)
            if (CPU_ISSET(c, &mask))
                cpus.push_back(c);
#ifdef _OPENMP
    // With bound OpenMP places the main thread's mask can name just one place.
    if (omp_get_place_num() >= 0) {
        std::set<int> places;
        for (int i = 0; i < omp_get_num_places(); i++) {
            std::vector<int> ids(omp_get_place_num_procs(i));
            omp_get_place_proc_ids(i, ids.data());
            for (int c : ids)
                if (c >= 0 && c < CPU_SETSIZE)
                    places.insert(c);
        }
        if (!places.empty())
            cpus.assign(places.begin(), places.end());
    }
#endif
    return cpus;
}
static std::vector<int> rank_cpus;
#endif

extern "C" int ccubes_portfolio_cpu_ids(int *ids, int capacity) {
#ifdef __linux__
    try {
        auto cpus = available_cpus();
        if (ids && cpus.size() <= (size_t)capacity)
            std::copy(cpus.begin(), cpus.end(), ids);
        return (int)cpus.size();
    } catch (const std::bad_alloc &) {
        return 0;
    }
#else
    (void)ids;
    (void)capacity;
    return 0;
#endif
}
extern "C" int ccubes_portfolio_bind_rank(const int *ids, int count) {
#ifdef __linux__
    try {
        rank_cpus.assign(ids, ids + count);
    } catch (const std::bad_alloc &) {
        return 0;
    }
#else
    (void)ids;
    (void)count;
#endif
    return count;
}
static void pin_group(int group) {
#ifdef __linux__
    const auto cpus = rank_cpus.empty() ? available_cpus() : rank_cpus;
    if (4 * (size_t)group + 4 > cpus.size())
        return;
    cpu_set_t selected;
    CPU_ZERO(&selected);
    for (int i = 0; i < 4; i++)
        CPU_SET(cpus[4 * (size_t)group + i], &selected);
    sched_setaffinity(0, sizeof(selected), &selected);
#else
    (void)group;
#endif
}
extern "C" void ccubes_run_local_groups(const RwlsPortfolioJob *job, int first, int count,
                                        const uint64_t *on, const uint64_t *off,
                                        const uint64_t *coverage, const int *patterns,
                                        const int *start,
                                        const ProgressiveNativeFeasibilityJumpOptions *o,
                                        RwlsGroupResult *results) {
    std::vector<std::thread> workers;
    for (int i = 0; i < count; i++)
        results[i].role = ccubes_rwls_portfolio_role(first + i, job->repair);
    try {
        for (int i = 0; i < count; i++)
            workers.emplace_back([&, i] {
                try {
                    pin_group(i);
                } catch (const std::bad_alloc &) {
                    return;
                }
                int id = first + i;
                RwlsGroupRole role = results[i].role;
                if (role == RWLS_GROUP_REPAIR_SMALL || role == RWLS_GROUP_REPAIR_WIDE)
                    run_repair_group(*job, id, coverage, patterns, start,
                                     o->deadline_nanoseconds, results[i]);
                else
                    run_group(job, id, role, on, off, coverage, patterns, start, o, results + i);
            });
    } catch (const std::exception &) {
    }
    for (auto &worker : workers)
        worker.join();
}
