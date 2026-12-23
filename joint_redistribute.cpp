/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */

#include "joint_redistribute.h"
#include "lut_packing.hpp"
#include "lut_window.hpp"
#include "lut_worker.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <ctime>
#include <map>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <mutex>
#include <random>
#include <tuple>
#include <stdexcept>
#include <vector>

struct JointPoints {
    int width, outputs;
    JointPoints(int w, int k) : width(w), outputs(k) {}
    virtual ~JointPoints() = default;
    virtual bool validate(JointOutput *, uint64_t, JointImprovement &) const = 0;
    virtual bool trial(JointOutput *, uint64_t, double, bool, uint32_t,
                       bool, int, JointImprovement &) const = 0;
};

namespace {
using Clock = std::chrono::steady_clock;
using Word = uint64_t;
// A negative duration explicitly selects work-driven stopping. Do not
// convert an unbounded nanosecond sentinel into a signed clock duration.
Clock::time_point joint_deadline(double seconds) {
    return seconds < 0 ? Clock::time_point::max()
                       : Clock::now() + std::chrono::nanoseconds(int64_t(seconds*1e9));
}
template<class T> using Vec = std::pmr::vector<T>;

// Bound peak live scratch, including the separator's recursive search.
class Budget : public std::pmr::memory_resource {
    // A transfer's parallel scratch shares the same hard cap as the serial
    // cover. Synchronize allocator bookkeeping only during worker queues.
    std::mutex guard;
    void *do_allocate(size_t n, size_t align) override {
        std::unique_lock<std::mutex> lock(guard,std::defer_lock);
        if (shared) lock.lock();
        if (n > left) throw std::bad_alloc();
        void *p = std::pmr::new_delete_resource()->allocate(n, align);
        take(n);
        return p;
    }
    void do_deallocate(void *p, size_t n, size_t align) override {
        std::unique_lock<std::mutex> lock(guard,std::defer_lock);
        if (shared) lock.lock();
        std::pmr::new_delete_resource()->deallocate(p, n, align);
        left += n;
    }
    bool do_is_equal(const std::pmr::memory_resource &b) const noexcept override {
        return this == &b;
    }
public:
    bool shared=false;
    uint64_t left;
    uint64_t capacity, &peak;
    Budget(uint64_t bytes, uint64_t &used) : left(bytes), capacity(bytes), peak(used) {}
    void take(uint64_t bytes) {
        left -= bytes;
        peak = std::max(peak, capacity - left);
    }
};

template<int N> struct Bits {
    static constexpr int capacity=64*N;
    std::array<Word, N> words{};
    void set(int i) { words[i/64] |= Word(1) << (i%64); }
    bool test(int i) const { return (words[i/64] >> (i%64)) & 1; }
    int count() const {
        int n = 0;
        for (Word w : words) n += __builtin_popcountll(w);
        return n;
    }
    explicit operator bool() const {
        Word any = 0;
        for (Word w : words) any |= w;
        return any != 0;
    }
    bool operator<(const Bits &b) const { return words < b.words; }
    Bits operator&(const Bits &b) const {
        Bits c;
        for (int j = 0; j < N; ++j) c.words[j] = words[j] & b.words[j];
        return c;
    }
    Bits operator|(const Bits &b) const {
        Bits c;
        for (int j = 0; j < N; ++j) c.words[j] = words[j] | b.words[j];
        return c;
    }
    Bits operator^(const Bits &b) const {
        Bits c;
        for (int j = 0; j < N; ++j) c.words[j] = words[j] ^ b.words[j];
        return c;
    }
    Bits without(const Bits &b) const { return *this ^ (*this & b); }
    template<class F> void each(F f) const {
        for (int j = 0; j < N; ++j)
            for (Word w = words[j]; w; w &= w - 1)
                f(j*64 + __builtin_ctzll(w));
    }
};

// All trials revisit the same point set many times. Keep the coordinates
// contiguous and enumerate only points forbidden by a required output.
// Ascending point order preserves the bounded search's tie breaking.
template<class B> class OffIndex {
    Vec<B> points;
    Vec<Word> columns;
    size_t words=0;
public:
    explicit OffIndex(Budget &m) : points(&m), columns(&m) {}

    template<class Rows> void build(const Rows &rows, int outputs) {
        words = (rows.size() + 63) / 64;
        points.reserve(rows.size());
        columns.resize(words * outputs);
        for (size_t j = 0; j < rows.size(); ++j) {
            points.push_back(rows[j].x);
            rows[j].off.each([&](int o) {
                columns[o * words + j/64] |= Word(1) << (j%64);
            });
        }
    }

    // Read a single OFF column in place. For several outputs, form
    // only the next word of their union, in the original point order.
    struct Forbidden {
        const Word *cols[B::capacity];
        int size=0;
        Forbidden(const OffIndex &off,B required) {
            required.each([&](int o){ cols[size++]=off.columns.data()+o*off.words; });
        }
        Word at(size_t j) const {
            Word w=cols[0][j];
            for (int i=1;i<size;++i) w|=cols[i][j];
            return w;
        }
    };
    template<class F> bool visit(B required,F fn) const {
        if (!required) return true;
        const Forbidden blocked(*this,required);
        for (size_t j=0;j<words;++j)
            for (Word w=blocked.at(j); w; w&=w-1)
                if (!fn(points[64*j+__builtin_ctzll(w)])) return false;
        return true;
    }

    // Even the strongest possible cube must cover every required row.
    // If it also covers an OFF row, removing literals cannot rescue it.
    template<class Need> bool conflict(const Need &n,const Vec<Word> &inputs) const {
        const Forbidden blocked(*this,n.required);
        const Word *common[B::capacity];
        int count=0;
        n.common.each([&](int i) {
            common[count++]=inputs.data()+(2*i+n.x.test(i))*words;
        });
        for (size_t j=0;j<words;++j) {
            Word w=blocked.at(j);
            for (int i=0;w && i<count;++i) w&=common[i][j];
            if (w) return true;
        }
        return false;
    }
};

// A cube must retain a common sign on all its required points and
// distinguish them from every OFF point of every required output.
// Each such difference is an edge. Search short hitting sets, branching
// on the tightest edge and bounding with a packing of disjoint edges.
template<class B> class Separator {
    Vec<Vec<B>> buckets, stack;
    B answer;
    int nodes, best;

    void search(B available, B used, int depth) {
        auto &edges = stack[depth];
        int cost = used.count();
        if (edges.empty()) {
            if (cost < best) { best = cost; answer = used; }
            return;
        }
        if (cost + 1 >= best || --nodes < 0 || depth == 64) return;
        B branch, packed;
        int lower = 0, shortest = INT_MAX, seen = 0;
        for (B e : edges) {
            B choices = e & available;
            if (!choices) return;
            int n = choices.count();
            if (n < shortest) { shortest = n; branch = choices; }
            if (!(choices & packed)) {
                packed = packed | choices;
                if (++lower + cost >= best) return;
            }
            if (++seen == 192) break;
        }
        while (branch && cost + lower < best && nodes >= 0) {
            int weight = -1, pick = 0;
            branch.each([&](int i) {
                int hits = 0;
                for (size_t j = 0; j < std::min<size_t>(512, edges.size()); ++j)
                    hits += edges[j].test(i);
                if (hits > weight) { weight = hits; pick = i; }
            });
            B bit;
            bit.set(pick);
            branch = branch ^ bit;
            available = available ^ bit;
            auto &next = stack[depth+1];
            next.clear();
            bool feasible = true;
            for (B e : edges) if (!e.test(pick)) {
                if (!(e & available) || cost + 2 >= best) { feasible = false; break; }
                next.push_back(e);
            }
            if (feasible) search(available, used | bit, depth+1);
        }
    }
public:
    // Local to this lane, including speculative checks beyond the stop.
    size_t screened=0, rejected=0;
    Separator(Budget &mem, int width)
        : buckets(&mem), stack(&mem) {
        buckets.resize(width + 1);
        stack.resize(65);
    }
    template<class F>
    bool visit(const OffIndex<B> &off, B required, F fn) {
        return off.visit(required,fn);
    }
    template<class Need>
    bool solve(const OffIndex<B> &off, const Need &n, int limit, int work, B &mask) {
        if (limit < 0 || !n.required || (n.required & n.forbidden)) return false;
        B forced;
        for (auto &v : buckets) v.clear();
        if (!visit(off, n.required, [&](const B &x) {
            B edge = (x ^ n.x) & n.common;
            if (!edge) return false;
            if (edge & forced) return true;
            int k = edge.count();
            if (k == 1) {
                forced = forced | edge;
                if (forced.count() > limit) return false;
            } else buckets[k].push_back(edge);
            return true;
        })) return false;
        auto &first = stack[0];
        first.clear();
        for (const auto &v : buckets)
            for (B e : v) if (!(e & forced)) first.push_back(e);
        nodes = work;
        best = limit + 1;
        search(n.common.without(forced), forced, 0);
        if (best > limit) return false;
        mask = answer;
        return true;
    }
};

template<int N> struct Points final : JointPoints {
    using B = Bits<N>;
    struct Point { B x, on, off; };
    uint64_t peak = 0;
    Budget mem;
    B constants;
    Vec<Point> rows;
    OffIndex<B> off;
    Vec<Word> columns;

    Points(int w, int k, uint64_t bytes)
        : JointPoints(w,k), mem(bytes, peak), rows(&mem), off(mem), columns(&mem) {}

    // Each point carries separate ON and OFF masks. An unspecified bit
    // imposes no obligation and never rules out an attachment.
    bool build(const JointOutput *data, Clock::time_point deadline) {
        std::pmr::map<B, int> index(&mem);
        for (int o = 0; o < outputs; ++o) {
            const auto &d = data[o];
            if (!d.negatives) constants.set(o);
            for (int on = 0; on <= 1; ++on) {
                const int *p = on ? d.on : d.off;
                int size = on ? d.positives : d.negatives;
                for (int j = 0; j < size; ++j, p += width) {
                    if (!(j % 4096) && Clock::now() >= deadline) return false;
                    B x;
                    for (int i = 0; i < width; ++i) {
                        if (p[i] == 2) x.set(i);
                        else if (p[i] != 1) return false;
                    }
                    if (rows.size() >= size_t(INT_MAX / outputs)) return false;
                    auto entry = index.try_emplace(x, int(rows.size()));
                    if (entry.second) { rows.emplace_back(); rows.back().x = x; }
                    auto &r = rows[entry.first->second];
                    (on ? r.on : r.off).set(o);
                }
            }
        }
        return index_rows();
    }

    bool index_rows() {
        if (rows.empty()) return false;
        off.build(rows, outputs);
        size_t words = (rows.size()+63)/64;
        columns.resize(2 * width * words);
        for (size_t j = 0; j < rows.size(); ++j) {
            auto &r = rows[j];
            if (r.on & r.off) return false;
            for (int i = 0; i < width; ++i)
                columns[(2*i+r.x.test(i))*words + j/64] |= Word(1) << (j%64);
        }
        return true;
    }

    bool validate(JointOutput *, uint64_t, JointImprovement &) const override;
    bool trial(JointOutput *, uint64_t, double, bool, uint32_t,
               bool, int, JointImprovement &) const override;
};

// A separator search is a pure function of the care index, signed common
// coordinates, required pins, literal ceiling and node limit. Keep a bounded
// direct-mapped cache. Hash collisions can only evict a result.
template<class B> struct CutMemo {
    B common, value, required, mask;
    int limit=0, nodes=0;
    bool ok=false;
    template<class Need> bool matches(const Need &n,int cap,int budget) const {
        return nodes==budget && limit==cap && !(n.common ^ common) &&
               !(n.required ^ required) && !((n.x & common) ^ value);
    }
};
template<int N> class Cover {
    using B = Bits<N>;
    using Point = typename Points<N>::Point;
    struct Product {
        B mask, value, pins;
        Vec<int> hits;
        bool live = false;
        explicit Product(Budget &mem) : hits(&mem) {}
    };
    struct Need {
        B x, common, required, forbidden;
        int count = 0;
        // All OFF differences depend only on the required outputs and
        // signed coordinates common to every point of the request.
        bool same_edges(const Need &other) const {
            return !(required ^ other.required) && !(common ^ other.common) &&
                   !((x ^ other.x) & common);
        }
        void add(const Point &r, B pins, B inputs) {
            if (!count) { x = r.x; common = inputs; }
            common = common.without(x ^ r.x);
            required = required | pins;
            forbidden = forbidden | r.off;
            count += pins.count();
        }
    };
    struct Filter {
        Need need;
        // A sample of short differences rejects impossible recipients cheaply.
        B forced;
        Vec<B> edges;
        explicit Filter(Budget &mem) : edges(&mem) {}
        bool permits(const Point &r, B pin) const {
            if (!need.count || (need.required & r.off) || (pin & need.forbidden)) return false;
            B common = need.common.without(need.x ^ r.x);
            if (forced.without(common)) return false;
            for (B e : edges) if (!(e & common)) return false;
            return true;
        }
    };

    Budget &mem;
    JointOutput *data;
    int width, outputs;
    Clock::time_point deadline;
    B inputs, constants;
    const Vec<Point> &rows;
    const Vec<Word> &columns;
    const OffIndex<B> &off;
    Vec<B> single, missing;
    Vec<Product> products;
    Vec<Word> matches;
    Vec<int> counts, order;
    Vec<Filter> filters;
    // In shuffled order, one bit per potential recipient. Each column
    // marks conflicts with one output requirement or signed input.
    Vec<Word> conflicts, eligible;
    Vec<int> rank;
    struct FailedPolish {
        Need need;
        int limit = -1, nodes = 0;
    };
    Vec<FailedPolish> failed;
    Separator<B> separator;
    Vec<CutMemo<B>> *memo=nullptr;
    lut::TransferInfo *metrics=nullptr;
    const lut::TransferDispatch *dispatch=nullptr;
    std::vector<std::unique_ptr<Separator<B>>> lanes;
    struct Trial {
        Need need;
        B mask;
        bool tried=false,hit=false,ok=false;
    };
    struct Recipient {
        int id, limit;
        Trial trial;
    };
    Vec<Recipient> recipients{&mem};
    lut::RecipientWindow lookahead;
    CutMemo<B> &slot(const Need &n,int limit,int nodes) const {
        Word h=Word(limit)*31+nodes;
        for (B bits:{n.common,n.x & n.common,n.required})
            for (Word w:bits.words) h=(h^w)*UINT64_C(0x9e3779b97f4a7c15);
        return (*memo)[(h^(h>>32))%memo->size()];
    }
    void probe(Trial &t,int limit,int nodes,Separator<B> &solver,bool screen_off=false) const {
        t.tried=true;
        if (!t.need.required || limit<0 || (t.need.required & t.need.forbidden)) return;
        auto &e=slot(t.need,limit,nodes);
        t.hit=e.matches(t.need,limit,nodes);
        if (t.hit) { t.mask=e.mask; t.ok=e.ok; }
        else {
            if (screen_off) {
                ++solver.screened;
                if (off.conflict(t.need,columns)) {
                    ++solver.rejected;
                    t.ok=false;
                    return;
                }
            }
            t.ok=solver.solve(off,t.need,limit,nodes,t.mask);
        }
    }
    void remember(const Trial &t,int limit,int nodes) {
        if (t.hit) { ++metrics->hits; return; }
        ++metrics->solves;
        auto &n=t.need;
        if (limit<0 || !n.required || (n.required & n.forbidden)) return;
        slot(n,limit,nodes)={n.common,n.x & n.common,n.required,t.mask,limit,nodes,t.ok};
    }
    bool solve(const Need &n,int limit,int nodes,B &mask) {
        if (!memo) return separator.solve(off,n,limit,nodes,mask);
        Trial t;
        t.need=n;
        probe(t,limit,nodes,separator);
        remember(t,limit,nodes);
        mask=t.mask;
        return t.ok;
    }
    template<class F> void dispatch_lanes(const char *name,size_t count,F fn) {
        struct Guard {
            Budget &m;
            explicit Guard(Budget &b): m(b) { m.shared=true; }
            ~Guard() { m.shared=false; }
        } lock(mem);
        (*dispatch)(name,count,fn);
    }
    template<class F> void parallel(const char *name,F fn) {
        dispatch_lanes(name,lanes.size(),[&](size_t lane) {
            for (size_t j=lane;j<order.size();j+=lanes.size()) fn(order[j],*lanes[lane]);
        });
    }
    std::mt19937 random{1};
    int method = JOINT_RELAX;
    // Zero preserves ordinary IPC's product-first objective. In LUT mode
    // charge each attached output for the literals and a K-dependent sum
    // cost. This only ranks proposals. Actual packed node counts select
    // between the original and redistributed networks.
    int lut_k = 0, connection_charge = 0;
    int price(const Product &p) const {
        int literals = p.mask.count();
        return lut_k ? (literals + connection_charge)*p.pins.count() : literals;
    }

    bool stopped() const { return Clock::now() >= deadline; }

    // Intersect literal columns once per geometry, for all outputs.
    Product classify(B mask, B x) {
        Product p(mem);
        p.mask = mask;
        p.value = x & mask;
        std::fill(matches.begin(), matches.end(), ~Word(0));
        if (rows.size()%64) matches.back() = (Word(1) << (rows.size()%64)) - 1;
        mask.each([&](int i) {
            auto col = columns.data() + (2*i+x.test(i))*matches.size();
            for (size_t j = 0; j < matches.size(); ++j) matches[j] &= col[j];
        });
        B forbidden;
        for (size_t j = 0; j < matches.size(); ++j)
            for (Word w = matches[j]; w; w &= w-1) {
                int r = int(64*j) + __builtin_ctzll(w);
                p.hits.push_back(r);
                p.pins = p.pins | rows[r].on;
                forbidden = forbidden | rows[r].off;
            }
        p.pins = p.pins.without(forbidden);
        return p;
    }

    void change(Product &p, int delta) {
        p.live = delta > 0;
        for (int j : p.hits) {
            auto &r = rows[j];
            (r.on & p.pins).each([&](int o) {
                int n = (counts[size_t(j)*outputs+o] += delta);
                B bit;
                bit.set(o);
                if (n == 1 || n == 1 + delta) single[j] = single[j] ^ bit;
                if (n == 0 || n == delta) missing[j] = missing[j] ^ bit;
            });
        }
    }

    Need unique(const Product &p) const {
        Need n;
        for (int j : p.hits) {
            B pins = p.pins & single[j];
            if (pins) n.add(rows[j], pins, inputs);
        }
        return n;
    }

    bool read_products(JointImprovement &score, uint64_t &links, bool exact_pins = false) {
        std::pmr::map<std::pair<B,B>, B> merged(&mem);
        for (int o = 0; o < outputs; ++o) {
            const auto &d = data[o];
            if (d.terms < 0 || (d.terms && !d.solution) || d.terms > INT_MAX / width) return false;
            for (int j = 0; j < d.terms; ++j) {
                B mask, x;
                for (int i = 0; i < width; ++i) {
                    int v = d.solution[i*d.terms+j];
                    if (v < 0 || v > 2) return false;
                    if (v) mask.set(i);
                    if (v == 2) x.set(i);
                }
                merged[{mask, x}].set(o);
            }
        }
        if ((!exact_pins && merged.empty()) || merged.size() >= INT_MAX) return false;
        score.initial = int(merged.size());
        for (const auto &entry : merged) {
            if (stopped()) return false;
            auto p = classify(entry.first.first, entry.first.second);
            // Check the actual attachments before any legal expansion.
            if (exact_pins) {
                if (entry.second.without(p.pins)) return false;
                p.pins = entry.second;
            }
            score.initial_literals += p.mask.count();
            links += entry.second.count();
            change(p, 1);
            products.push_back(std::move(p));
        }
        for (B mask : missing) if (mask) return false;
        order.resize(products.size());
        std::iota(order.begin(), order.end(), 0);
        return true;
    }

    void refresh(int i,Separator<B> &solver) {
        auto &f = filters[i];
        Need prior = f.need;
        f.need = unique(products[i]);
        if (prior.same_edges(f.need)) return;
        f.edges.clear();
        f.forced = {};
        const auto &n = f.need;
        if (!n.count) return;
        solver.visit(off, n.required, [&](const B &x) {
            B edge = (x ^ n.x) & n.common;
            int k = edge.count();
            if (k == 1) f.forced = f.forced | edge;
            else if (k <= 12 && f.edges.size() < 80) f.edges.push_back(edge);
            return true;
        });
    }

    void toggle_filter(int i) {
        const Filter &f = filters[i];
        size_t pos = rank[i];
        Word bit = Word(1) << (pos%64);
        auto toggle = [&](int col) { conflicts[col*eligible.size() + pos/64] ^= bit; };
        f.need.forbidden.each(toggle);
        f.need.required.each([&](int o) { toggle(outputs + o); });
        f.forced.each([&](int j) { toggle(2*outputs + 2*j + !f.need.x.test(j)); });
    }

    void update_filter(int i) {
        toggle_filter(i);
        refresh(i,separator);
        toggle_filter(i);
    }

    // Intersect exactly the same necessary conditions as Filter::permits
    // in batches of 64. Remaining recipients still undergo the full test.
    void screen(const Point &r, B pin) {
        std::fill(eligible.begin(), eligible.end(), ~Word(0));
        if (order.size()%64) eligible.back() = (Word(1) << (order.size()%64)) - 1;
        auto reject = [&](int col) {
            const Word *bits = conflicts.data() + col*eligible.size();
            for (size_t w = 0; w < eligible.size(); ++w) eligible[w] &= ~bits[w];
        };
        pin.each(reject);
        r.off.each([&](int o) { reject(outputs + o); });
        for (int j = 0; j < width; ++j) reject(2*outputs + 2*j + r.x.test(j));
    }

    // An offer changes no coverage until its winner is installed. Workers
    // can inspect the same products, missing rows and memo in parallel.
    // Each uses a private separator, including its OFF-row scratch space.
    void check_recipients(int x,B pin,int extra,size_t team) {
        const size_t count=recipients.size();
        auto check=[&](size_t j,Separator<B> &solver) {
            auto &r=recipients[j];
            const auto &p=products[r.id];
            auto &t=r.trial;
            t.need=unique(p);
            t.need.add(rows[x],pin,inputs);
            if (t.need.required & t.need.forbidden) return;
            r.limit=p.mask.count()+extra;
            probe(t,r.limit,96,solver,true);
        };
        if (team<2 || count<4) {
            for (size_t j=0;j<count;++j) check(j,separator);
            return;
        }
        // Reserve a first probe per lane, then balance early rejections
        // against the occasional expensive search within this batch.
        std::atomic<size_t> next{team};
        dispatch_lanes("transfer_candidates",team,[&](size_t lane) {
            size_t jobs=0;
            for (size_t j=lane;j<count;j=next.fetch_add(1,std::memory_order_relaxed)) {
                ++jobs;
                check(j,*lanes[lane]);
            }
            if (lut::worker_counts) {
                lut::worker_counts->jobs+=jobs;
                lut::worker_counts->claims+=jobs-1;
            }
        });
    }

    // Cached obligations are a screening heuristic only. Recompute the
    // recipient's private points after each removal, including points
    // previously covered by exactly the target and the recipient.
    int offer(int x, const Vec<int> &loss, int room, Product &winner, int remaining,
              const Vec<std::pair<int,Product>> &undo) {
        B pin;
        missing[x].each([&](int o) { if (!pin) pin.set(o); });
        int best = -1, score = INT_MIN, offers = 0;
        screen(rows[x], pin);
        size_t w = 0;
        auto next_recipient=[&]() -> int {
            for (;;) {
                while (w < eligible.size() && !eligible[w]) ++w;
                if (w == eligible.size()) return -1;
                int i = order[64*w + __builtin_ctzll(eligible[w])];
                eligible[w] &= eligible[w]-1;
                auto &p = products[i];
                if (!p.live || !filters[i].permits(rows[x], pin)) continue;
                if (std::any_of(undo.begin(), undo.end(), [i](const auto &u){return u.first == i;}))
                    continue;
                return i;
            }
        };
        auto consider=[&](int i,const Need &n,B mask) {
            const auto &p=products[i];
            // LUT offers use exactly the requested pins. Only the winner
            // needs its full hit list when the coordinator installs it.
            Product q(mem);
            if (lut_k) {
                q.mask=mask;
                q.value=n.x & mask;
                q.pins=n.required;
            } else q=classify(mask,n.x);
            int gain = 0;
            for (int j : loss)
                if (!((rows[j].x ^ n.x) & mask))
                    gain += (q.pins & missing[j]).count();
            int diff = price(q) - price(p);
            if (gain == remaining && diff > room) return false;
            int value = gain*24 - diff*4 + std::min(12, q.pins.without(constants).count());
            if (value > score) { score = value; best = i; winner = std::move(q); }
            return ++offers >= (method == JOINT_CHAIN ? 9 : 6) || (gain == remaining && diff <= 0);
        };
        const int extra=std::min(6,room+2);
        if (lanes.empty()) {
            for (int i;(i=next_recipient())>=0;) {
                const auto &p=products[i];
                Need n=unique(p);
                n.add(rows[x],pin,inputs);
                if (n.required & n.forbidden) continue;
                B mask;
                if (solve(n,p.mask.count()+extra,96,mask) && consider(i,n,mask)) break;
            }
        } else {
            const int stop=method==JOINT_CHAIN ? 9 : 6;
            bool done=false,missed=false;
            while (!done) {
                size_t window=lookahead.size(lanes.size(),stop-offers,missed);
                recipients.clear();
                while (recipients.size()<window) {
                    int i=next_recipient();
                    if (i<0) { done=true; break; }
                    recipients.push_back({i,0,{}});
                }
                if (recipients.empty()) break;
                const size_t count=recipients.size();
                const size_t team=count<4 ? 1 : lookahead.lanes(lanes.size(),count);
                const auto start=Clock::now();
                check_recipients(x,pin,extra,team);
                const double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
                ++metrics->windows;
                metrics->reduced+=team<lanes.size();
                metrics->widest=std::max(metrics->widest,window);
                if (!metrics->narrowest || window<metrics->narrowest) metrics->narrowest=window;
                metrics->evaluated+=count;
                const size_t before=metrics->consumed;
                const int prior=offers;
                for (auto &r:recipients) {
                    ++metrics->consumed;
                    auto &t=r.trial;
                    if (!t.tried) continue;
                    // Earlier recipients may have populated or evicted the
                    // same slot. The answer is pure for this exact key.
                    t.hit=r.limit>=0 && t.need.required &&
                          slot(t.need,r.limit,96).matches(t.need,r.limit,96);
                    remember(t,r.limit,96);
                    if (t.ok && consider(r.id,t.need,t.mask)) { done=true; break; }
                }
                missed=offers==prior;
                if (team>1) lookahead.observe(count,metrics->consumed-before,offers-prior,team,us);
            }
        }
        if (lut_k && best>=0) {
            B pins=winner.pins;
            winner=classify(winner.mask,winner.value);
            winner.pins=pins;
        }
        return best;
    }

    // A negative allowance requires complete deletion. Otherwise the
    // residual separator must cost strictly less than the available room.
    bool move(int target, int limit, int allowance) {
        Product &p = products[target];
        if (!p.live || unique(p).count > limit) return false;
        change(p, -1);
        Vec<int> loss(&mem);
        for (int r : p.hits) if (missing[r]) loss.push_back(r);
        std::shuffle(loss.begin(), loss.end(), random);
        Vec<std::pair<int,Product>> undo(&mem);
        int room = lut_k ? price(p)-1 : p.mask.count() + (allowance < 0 ? 6 : allowance);
        bool success = false;
        for (;;) {
            Need left;
            int x = -1;
            for (int r : loss) if (missing[r]) {
                if (x < 0) x = r;
                left.add(rows[r], missing[r], inputs);
            }
            if (x < 0) { success = room >= 0; break; }
            if (stopped()) break;
            B mask;
            int limit = lut_k ? room/left.required.count() - connection_charge : room-1;
            if ((lut_k || allowance >= 0) && !undo.empty() &&
                solve(left, limit, 128, mask)) {
                p = classify(mask, left.x);
                if (lut_k) p.pins = left.required;
                change(p, 1);
                update_filter(target);
                success = true;
                break;
            }
            if (undo.size() == (method == JOINT_CHAIN ? 16u : 10u)) break;
            Product next(mem);
            int i = offer(x, loss, room, next, left.count, undo);
            if (i < 0) break;
            room += price(products[i]) - price(next);
            change(products[i], -1);
            undo.emplace_back(i, std::move(products[i]));
            products[i] = std::move(next);
            change(products[i], 1);
        }
        for (auto &u : undo) {
            if (success) update_filter(u.first);
            else {
                change(products[u.first], -1);
                products[u.first] = std::move(u.second);
                change(products[u.first], 1);
            }
        }
        if (!success) change(p, 1);
        return success;
    }

    // A product can become redundant or admit a shorter separator even
    // when its current literals cannot be deleted one by one.
    int polish(int nodes = 512, bool reshape = false) {
        // Precompute against a read-only snapshot. Earlier commits can
        // change private points, so the serial pass revalidates every key.
        Vec<Trial> trials(&mem);
        if (!lanes.empty()) {
            trials.resize(products.size());
            parallel("transfer_polish",[&](int i,Separator<B> &solver) {
                const auto &p=products[i];
                if (!p.live) return;
                auto &t=trials[i];
                t.need=unique(p);
                if (!t.need.count) return;
                int limit=p.mask.count()-(reshape ? 0 : 1);
                auto &last=failed[i];
                if (last.limit==limit && last.nodes==nodes && last.need.same_edges(t.need)) return;
                probe(t,limit,nodes,solver);
            });
        }
        int changed = 0;
        for (int i : order) {
            Product &p = products[i];
            if (!p.live) continue;
            Need n = unique(p);
            if (!n.count) { change(p, -1); ++changed; continue; }
            if (stopped()) break;
            // The bounded separator is deterministic for identical edges,
            // literal limit and node budget. Recheck whenever any changes.
            int limit = p.mask.count() - (reshape ? 0 : 1);
            auto &last = failed[i];
            if (last.limit == limit && last.nodes == nodes && last.need.same_edges(n)) continue;
            B mask;
            bool ok;
            if (!trials.empty() && trials[i].tried && trials[i].need.same_edges(n) &&
                bool(trials[i].need.required & trials[i].need.forbidden)==bool(n.required & n.forbidden)) {
                const auto &t=trials[i];
                remember(t,limit,nodes);
                mask=t.mask;
                ok=t.ok;
            } else {
                if (!trials.empty()) ++metrics->rechecks;
                ok=solve(n,limit,nodes,mask);
            }
            if (ok) {
                change(p, -1);
                p = classify(mask, n.x);
                if (lut_k) p.pins = n.required;
                change(p, 1);
                ++changed;
            } else {
                last = {n, limit, nodes};
            }
        }
        return changed;
    }

    void improve(bool fast, JointImprovement &score, bool follow) {
        for (size_t i = 0; i < products.size(); ++i) filters.emplace_back(mem);
        rank.resize(order.size());
        eligible.resize((order.size()+63)/64);
        conflicts.resize(2*(width+outputs)*eligible.size());
        // On a follow-up, permit up to two extra literals on a partial
        // transfer for three passes. Then require cost-neutral or cheaper
        // transfers for up to six passes. Polish after each phase.
        const int phases = follow ? 2 : 1;
        for (int phase = 0; phase < phases && !stopped(); ++phase) {
            const int passes = fast ? 1 : follow ? (phase ? 6 : 3) : 16;
            for (int pass = 0; pass < passes && !stopped(); ++pass) {
                std::shuffle(order.begin(), order.end(), random);
                std::fill(conflicts.begin(), conflicts.end(), 0);
                if (!lanes.empty()) parallel("transfer_filters",[&](int i,Separator<B> &solver) {
                    if (products[i].live) refresh(i,solver);
                });
                for (size_t j = 0; j < order.size(); ++j) {
                    int i = order[j];
                    if (!products[i].live) continue;
                    if (stopped()) return;
                    rank[i] = int(j);
                    if (lanes.empty()) refresh(i,separator);
                    toggle_filter(i);
                }
                Vec<int> targets(order, &mem);
                std::sort(targets.begin(), targets.end(), [&](int a, int b) {
                    if (method == JOINT_SHARED || method == JOINT_SPARSE) {
                        int x = filters[a].need.required.count();
                        int y = filters[b].need.required.count();
                        if (x != y) return method == JOINT_SHARED ? x > y : x < y;
                    }
                    return filters[a].need.count < filters[b].need.count;
                });
                int changed = 0;
                int allowance = follow ? (phase ? 1 : 3) : (pass%3 == 2 ? 0 : -1);
                if (method == JOINT_DELETE) allowance = -1;
                if (method == JOINT_AGGRESSIVE && phase == 0) allowance = 5;
                if (method == JOINT_PERTURB && phase == 0 && pass == 0) {
                    std::shuffle(targets.begin(), targets.end(), random);
                    allowance = 6;
                }
                for (int t : targets) {
                    if (stopped()) return;
                    changed += move(t, follow ? 72 : std::min(48, 12 + pass*6), allowance);
                }
                if (!follow) changed += polish();
                ++score.passes;
                if (!changed && (follow || pass >= 2)) break;
            }
            if (follow)
                for (int p = 0; p < 4 && !stopped(); ++p)
                    if (!polish(1024)) break;
        }
    }

    bool publish(JointImprovement &score, uint64_t links) {
        // Keep a connection only when it has a witness. Sequential removal
        // also eliminates duplicate geometries, which have identical legal pins.
        for (int i : order) {
            auto &p = products[i];
            if (!p.live) continue;
            B pins = unique(p).required;
            change(p, -1);
            p.pins = pins;
            if (pins) change(p, 1);
        }
        // Validate from the point columns again, independently of move
        // counters. No output matrix is installed until the whole PLA passes.
        for (size_t j = 0; j < rows.size(); ++j) missing[j] = rows[j].on;
        for (const auto &p : products) if (p.live) {
            Product check = classify(p.mask, p.value);
            if (p.pins.without(check.pins)) return false;
            for (int j : check.hits) missing[j] = missing[j].without(p.pins);
            ++score.products;
            score.literals += p.mask.count();
            score.connections += p.pins.count();
            p.pins.each([&](int o) { ++data[o].count; });
        }
        for (B mask : missing) if (mask) return false;
        if (std::tie(score.products, score.literals, score.connections) >=
            std::tie(score.initial, score.initial_literals, links)) return false;
        Vec<int> pos(outputs, 0, &mem);
        for (int o = 0; o < outputs; ++o) if (data[o].count) {
            if (data[o].count > INT_MAX / width) return false;
            size_t bytes = size_t(data[o].count) * width * sizeof(int);
            if (bytes > mem.left) return false;
            mem.take(bytes);
            data[o].replacement = static_cast<int *>(std::calloc(1, bytes));
            if (!data[o].replacement) return false;
        }
        for (const auto &p : products) if (p.live)
            p.pins.each([&](int o) {
                int j = pos[o]++;
                p.mask.each([&](int i) {
                    data[o].replacement[i*data[o].count+j] = 1 + p.value.test(i);
                });
            });
        return true;
    }

public:
    Cover(Budget &m, JointOutput *d, const Points<N> &points, double seconds)
        : mem(m), data(d), width(points.width), outputs(points.outputs),
          deadline(joint_deadline(seconds)),
          constants(points.constants), rows(points.rows), columns(points.columns), off(points.off),
          single(rows.size(), B{}, &m), missing(&m), products(&m),
          matches((rows.size()+63)/64, 0, &m), counts(rows.size()*outputs, 0, &m),
          order(&m), filters(&m), conflicts(&m), eligible(&m), rank(&m),
          failed(&m), separator(m,width) {
        for (int i = 0; i < width; ++i) inputs.set(i);
        missing.reserve(rows.size());
        for (const auto &r : rows) missing.push_back(r.on);
    }
    void enable(Vec<CutMemo<B>> &cache,lut::TransferInfo &info,
                const lut::TransferDispatch &launch,int workers,size_t count) {
        memo=&cache;
        metrics=&info;
        dispatch=&launch;
        if (workers>1 && launch && count>1)
            for (size_t i=0;i<std::min<size_t>(workers,count);++i)
                lanes.emplace_back(std::make_unique<Separator<B>>(mem,width));
    }
    lut::Cover refine_lut(const lut::Cover &src, int k, bool literals_only) {
        lut_k = k;
        connection_charge = literals_only ? 0 : k-2;
        for (const auto &entry : src) {
            B mask, value;
            for (int j = 0; j < width; ++j) if (entry.first[j] != '-') {
                mask.set(j);
                if (entry.first[j] == '1') value.set(j);
            }
            auto p = classify(mask, value);
            B pins;
            for (int o : entry.second) pins.set(o);
            if (pins.without(p.pins)) throw std::logic_error("invalid IPC attachment");
            p.pins = pins;
            change(p, 1);
            order.push_back(int(products.size()));
            products.push_back(std::move(p));
        }
        for (B bit : missing) if (bit) throw std::logic_error("incomplete IPC cover");
        failed.resize(products.size());
        // Keep only the requested attachments. An incidental legal output
        // can be expensive to implement even if the product already exists.
        polish(20000);
        JointImprovement stats{};
        improve(true,stats,true);
        for (int pass = 0; pass < 4 && polish(20000); ++pass) {}
        lut::Cover result;
        for (int i : order) {
            auto &p = products[i];
            if (!p.live) continue;
            B pins = unique(p).required;
            change(p,-1);
            if (!pins) continue;
            p.pins = pins;
            change(p,1);
            std::string x(width,'-');
            p.mask.each([&](int j) { x[j] = p.value.test(j) ? '1' : '0'; });
            auto &out = result[x];
            pins.each([&](int o) { out.push_back(o); });
        }
        for (B bit : missing) if (bit) throw std::logic_error("incomplete LUT cover");
        if (metrics) {
            metrics->screened=separator.screened;
            metrics->rejected=separator.rejected;
            for (const auto &lane:lanes) {
                metrics->screened+=lane->screened;
                metrics->rejected+=lane->rejected;
            }
        }
        for (auto &entry : result) std::sort(entry.second.begin(),entry.second.end());
        return result;
    }

    bool validate(JointImprovement &score) {
        return read_products(score, score.connections, true);
    }

    bool run(bool fast, uint32_t seed, bool initial, int strategy, JointImprovement &score) {
        method = strategy;
        uint64_t links = 0;
        if (!read_products(score, links)) return false;
        failed.resize(products.size());
        if (seed) random.seed(seed);
        if (method == JOINT_MERGE) {
            // The input is the union of two independently valid parents.
            // Remove weak products first and retain each output only where
            // a witness requires it. Recheck the complete cover in publish.
            std::shuffle(order.begin(), order.end(), random);
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return products[a].hits.size() < products[b].hits.size();
            });
            return publish(score, links);
        }
        if (initial || !seed) polish();
        if (method == JOINT_LITERAL || method == JOINT_PERTURB) {
            std::shuffle(order.begin(), order.end(), random);
            polish(method == JOINT_LITERAL ? 2048 : 128, true);
        }
        improve(fast, score, seed != 0);
        return publish(score, links);
    }
};

template<int N>
bool Points<N>::validate(JointOutput *data, uint64_t bytes, JointImprovement &score) const {
    score = {};
    Budget scratch(bytes, score.peak_bytes);
    return Cover<N>(scratch, data, *this, -1).validate(score);
}

template<int N>
bool Points<N>::trial(JointOutput *data, uint64_t bytes, double seconds, bool fast,
                      uint32_t seed, bool initial, int method, JointImprovement &score) const {
    Budget scratch(bytes, score.peak_bytes);
    return Cover<N>(scratch, data, *this, seconds).run(fast, seed, initial, method, score);
}

template<int N>
JointPoints *prepare(const JointOutput *data, int width, int outputs, uint64_t bytes,
                     Clock::time_point deadline, uint64_t *live) {
    if (bytes <= sizeof(Points<N>)) return nullptr;
    auto p = std::make_unique<Points<N>>(width, outputs, bytes - sizeof(Points<N>));
    if (!p->build(data, deadline)) return nullptr;
    *live = bytes - p->mem.left;
    return p.release();
}
// Build the same bit-column index directly from the point PLA, without
// replicating a dense integer matrix for every output.
template<int N>
void index_care(Points<N> &points,const std::map<std::string,std::string> &care,
                const std::vector<int> &outputs,lut::TransferInfo *info) {
    auto start = std::chrono::steady_clock::now();
    auto cpu = std::clock();
    int width = points.width;
    for (const auto &row : care) {
        auto &r = points.rows.emplace_back();
        for (int j = 0; j < width; ++j) if (row.first[j] == '1') r.x.set(j);
        for (int o = 0; o < int(outputs.size()); ++o) {
            char y = row.second[outputs[o]];
            if (y != '-') (y == '1' ? r.on : r.off).set(o);
        }
    }
    if (!points.index_rows()) throw std::logic_error("invalid LUT care table");
    if (info) {
        info->index_wall = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        info->index_cpu = double(std::clock()-cpu)/CLOCKS_PER_SEC;
    }
}

template<int N>
lut::Cover refine(const lut::Cover &cover, const std::map<std::string,std::string> &care,
                  const std::vector<int> &outputs, int k, bool literals_only, lut::TransferInfo *info) {
    Points<N> points(int(care.begin()->first.size()),int(outputs.size()),UINT64_C(512)<<20);
    index_care(points,care,outputs,info);
    return Cover<N>(points.mem,nullptr,points,-1).refine_lut(cover,k,literals_only);
}

template<int N> struct TransferTable {
    Points<N> points;
    Vec<CutMemo<Bits<N>>> memo;
    TransferTable(int width,int outputs)
        : points(width,outputs,UINT64_C(512)<<20),memo(&points.mem) {}
    lut::Cover apply(const lut::Cover &input,int k,bool literals,lut::TransferInfo &info,
                     const lut::TransferDispatch &launch,int workers) {
        if (memo.empty()) {
            size_t cap=(size_t(16)<<20)/sizeof(CutMemo<Bits<N>>);
            memo.resize(std::min(cap,std::max<size_t>(256,16*input.size())));
        }
        Cover<N> work(points.mem,nullptr,points,-1);
        work.enable(memo,info,launch,workers,input.size());
        return work.refine_lut(input,k,literals);
    }
};

template<int N> auto make_table(const std::map<std::string,std::string> &care,
                                const std::vector<int> &outputs,lut::TransferInfo &info) {
    auto table=std::make_shared<TransferTable<N>>(int(care.begin()->first.size()),int(outputs.size()));
    index_care(table->points,care,outputs,&info);
    return [table](const lut::Cover &c,int k,bool literals,lut::TransferInfo &stats,
                   const lut::TransferDispatch &launch,int workers) {
        return table->apply(c,k,literals,stats,launch,workers);
    };
}
} // namespace

struct lut::TransferSession::Data {
    const std::map<std::string,std::string> &care;
    std::vector<int> outputs;
    int k,workers;
    TransferDispatch launch;
    std::function<Cover(const Cover &,int,bool,TransferInfo &,const TransferDispatch &,int)> table;
    Cover last,result;
    bool valid=false,previous_mode=false;
    Data(const std::map<std::string,std::string> &c,const std::vector<int> &o,int size,int team,
         TransferDispatch fn) : care(c),outputs(o),k(size),workers(team),launch(std::move(fn)) {}
};
lut::TransferSession::TransferSession(const std::map<std::string,std::string> &care,
                                      const std::vector<int> &outputs,int k,int workers,
                                      TransferDispatch dispatch)
    : data(std::make_shared<Data>(care,outputs,k,workers,std::move(dispatch))) {}

lut::Cover lut::TransferSession::apply(const Cover &input,bool literals,TransferInfo &info) {
    auto &d=*data;
    info={};
    if (d.valid && literals==d.previous_mode && input==d.last) {
        info.repeated=true;
        return d.result;
    }
    size_t size=std::max(d.care.begin()->first.size(),d.outputs.size());
    if (size>1024 || d.care.size()>INT_MAX/d.outputs.size() || input.size()>=INT_MAX)
        return redistribute(input,d.care,d.outputs,d.k,literals,&info);
    try {
        if (!d.table) {
            if (size<=128) d.table=make_table<2>(d.care,d.outputs,info);
            else if (size<=256) d.table=make_table<4>(d.care,d.outputs,info);
            else d.table=make_table<16>(d.care,d.outputs,info);
        }
        auto next=d.table(input,d.k,literals,info,d.launch,d.workers);
        d.valid=false;
        d.last=input;
        d.result=next;
        d.previous_mode=literals;
        d.valid=true;
        return next;
    } catch (const std::bad_alloc &) {
        // Do not let optional caches or extra scratch change the decision.
        d.table={};
        d.valid=false;
        return redistribute(input,d.care,d.outputs,d.k,literals,&info);
    }
}

lut::Cover lut::redistribute(const lut::Cover &cover,
        const std::map<std::string,std::string> &care, const std::vector<int> &outputs, int k, bool literals_only, TransferInfo *info) {
    if (info) *info = {};
    size_t size = std::max(care.begin()->first.size(),outputs.size());
    // This optional joint pass shares IPC's bitset limits. The scalar
    // polishers and the packer work independently of those limits.
    if (size > 1024 || care.size() > INT_MAX/outputs.size() || cover.size() >= INT_MAX) {
        if (info) info->status = "skipped_limits";
        return cover;
    }
    try {
        if (size <= 128) return refine<2>(cover,care,outputs,k,literals_only,info);
        if (size <= 256) return refine<4>(cover,care,outputs,k,literals_only,info);
        return refine<16>(cover,care,outputs,k,literals_only,info);
    } catch (const std::bad_alloc &) {
        if (info) info->status = "alloc_failed";
        return cover;
    }
}

extern "C" JointPoints *joint_points_create(const JointOutput *data, int width, int outputs,
                                           uint64_t bytes, double seconds, uint64_t *live) {
    *live = 0;
    int size = std::max(width, outputs);
    if (size > 1024 || outputs < 2 || width <= 0 || seconds == 0) return nullptr;
    auto deadline = joint_deadline(seconds);
    try {
        if (size <= 128) return prepare<2>(data, width, outputs, bytes, deadline, live);
        if (size <= 256) return prepare<4>(data, width, outputs, bytes, deadline, live);
        return prepare<16>(data, width, outputs, bytes, deadline, live);
    } catch (...) {
        return nullptr;
    }
}

extern "C" void joint_points_destroy(JointPoints *points) { delete points; }

extern "C" int joint_trial(const JointPoints *points, JointOutput *data, uint64_t bytes,
                           double seconds, int fast, uint32_t seed, int initial,
                           JointImprovement *result) {
    return joint_strategy_trial(points, data, bytes, seconds, fast, seed, initial,
                                JOINT_RELAX, result);
}

extern "C" int joint_strategy_trial(const JointPoints *points, JointOutput *data, uint64_t bytes,
                                    double seconds, int fast, uint32_t seed, int initial,
                                    int method, JointImprovement *result) {
    *result = {};
    for (int o = 0; o < points->outputs; ++o) {
        data[o].count = 0;
        data[o].replacement = nullptr;
    }
    try {
        if (seconds != 0 && points->trial(data, bytes, seconds, fast, seed, initial, method, *result)) return 1;
    } catch (...) {
        // No allocation failure may unwind into the C caller.
    }
    for (int o = 0; o < points->outputs; ++o) {
        std::free(data[o].replacement);
        data[o].replacement = nullptr;
        data[o].count = 0;
    }
    return 0;
}

extern "C" int joint_redistribute(JointOutput *data, int width, int outputs, uint64_t bytes,
                                  double seconds, int fast, JointImprovement *result) {
    return joint_follow_up(data, width, outputs, bytes, seconds, fast, 0, result);
}

extern "C" int joint_follow_up(JointOutput *data, int width, int outputs, uint64_t bytes,
                               double seconds, int fast, uint32_t seed, JointImprovement *result) {
    auto start = Clock::now();
    uint64_t live;
    JointPoints *points = joint_points_create(data, width, outputs, bytes, seconds, &live);
    if (!points) return 0;
    if (seconds > 0) seconds = std::max(0.0, seconds - std::chrono::duration<double>(Clock::now() - start).count());
    int ok = joint_trial(points, data, bytes-live, seconds, fast, seed, 0, result);
    result->peak_bytes += live;
    joint_points_destroy(points);
    return ok;
}

#include "joint_checkpoint.hpp"
