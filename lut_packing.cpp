/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#include "lut_packing.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace lut {
namespace {
using namespace std;
// A signed wire is twice its signal index plus its required value.
using Term = vector<int>;
using Sum = vector<Term>;
struct Choice { unsigned mask; int factor; };
struct Factor { double users = 0, price = 0; int used = 0; };
struct Tile {
    Term literals;
    vector<vector<Choice>> options;
    vector<Choice> solution;
    const Tile *original = nullptr;
    vector<vector<Choice>> history;
    const auto &choices() const { return original ? original->options : options; }
};
using Blocks = vector<Tile>;
// Only the chosen masks change between passes. Zero terminates a tile.
using Snapshot = vector<unsigned>;

// The mask addresses positions in a tile, never primary input indices.
// Keeping at most 16 positions bounds the subset DP even on very wide PLAs.
class Factors {
    vector<Factor> dict{1};
    map<array<int,4>,int> index;
    const Factors *base;
    map<string,size_t> row_index;
    vector<vector<double>> prices;
    bool record;

    int factor_id(array<int,4> key) {
        if (base) {
            auto old=base->index.find(key);
            if (old!=base->index.end()) return old->second;
        }
        auto entry=index.emplace(key,int(dict.size()));
        if (entry.second) dict.emplace_back();
        return entry.first->second;
    }

    void enumerate(Tile &t, int start, int depth, unsigned mask, array<int,4> key) {
        if (depth >= 2) {
            int id = factor_id(key);
            ++dict[id].users;
            t.options[__builtin_ctz(mask)].push_back({mask,id});
        }
        if (depth == 4) return;
        for (int j = start; j < int(t.literals.size()); ++j) {
            key[depth] = t.literals[j]+1;
            enumerate(t, j+1, depth+1, mask | (1u<<j), key);
        }
    }

    // Branch on the first uncovered literal. A group pays for one wire
    // and an amortized fraction of the LUT implementing the conjunction.
    struct Scratch {
        vector<double> cost;
        vector<Choice> path;
        size_t hits=0;
    };
    vector<Scratch> scratch;
    void partition(Tile &t,Scratch &local) const {
        unsigned full = (1u<<t.literals.size())-1;
        auto &cost=local.cost;
        auto &path=local.path;
        cost.assign(full+1,-1);
        if (path.size()<=full) path.resize(full+1);
        cost[0] = 0;
        auto search = [&](auto &visit, unsigned left) -> double {
            if (cost[left] >= 0) return cost[left];
            int first = __builtin_ctz(left);
            Choice best{1u<<first,0};
            double score = 1 + visit(visit,left ^ best.mask);
            for (auto v : t.choices()[first]) {
                if ((left & v.mask) != v.mask) continue;
                double price = dict[v.factor].price;
                if (price >= __builtin_popcount(v.mask) || price >= score) continue;
                double value = price + visit(visit,left ^ v.mask);
                if (value < score-1e-8) { score = value; best = v; }
            }
            path[left] = best;
            return cost[left] = score;
        };
        search(search,full);
        t.solution.clear();
        for (unsigned left = full; left;) {
            Choice ch = path[left];
            left ^= ch.mask;
            t.solution.push_back(ch);
        }
    }
public:
    vector<Blocks> rows;
    size_t reused=0;
    explicit Factors(const Cover &cover,const Factors *reference=nullptr,bool freeze=false)
        : base(reference),record(freeze) {
        if (base) dict.resize(base->dict.size());
        rows.reserve(cover.size());
        for (auto &entry : cover) {
            Blocks &blocks = rows.emplace_back();
            const string &x = entry.first;
            if (record) row_index.emplace(x,rows.size()-1);
            if (base) {
                auto it=base->row_index.find(x);
                if (it!=base->row_index.end()) {
                    for (const auto &old:base->rows[it->second]) {
                        auto &b=blocks.emplace_back();
                        b.literals=old.literals;
                        b.original=&old;
                        for (const auto &group:old.options)
                            for (auto v:group) ++dict[v.factor].users;
                    }
                    continue;
                }
            }
            for (int i = 0; i < int(x.size()); ++i) if (x[i] != '-') {
                if (blocks.empty() || blocks.back().literals.size() == 16) blocks.emplace_back();
                blocks.back().literals.push_back(2*i + (x[i]=='1'));
            }
            for (auto &b : blocks) {
                b.options.resize(b.literals.size());
                enumerate(b,0,0,0,{});
            }
        }
        if (!record) index.clear();
    }
    bool update(double weight,int step,const PackingTeam &team) {
        for (auto &f : dict) {
            f.price = 1 + weight / max(0.01,f.users);
            f.used = 0;
        }
        // A partition depends on every alternative price (including losing
        // factors), not just on the factors chosen in the previous cover.
        // Compare each price once per pass, then check each tile's dependencies.
        vector<unsigned char> changed;
        if (base && size_t(step)<base->prices.size()) {
            const auto &old=base->prices[step];
            changed.resize(old.size());
            for (size_t i=0;i<old.size();++i) changed[i]=old[i]!=dict[i].price;
        }
        if (record) {
            auto &snapshot=prices.emplace_back();
            snapshot.reserve(dict.size());
            for (const auto &f:dict) snapshot.push_back(f.price);
        }
        // The price table is immutable during a step. Each tile and its
        // history have one writer. Merge integer uses only after the barrier.
        constexpr size_t block=32;
        const size_t lanes=team.launch && rows.size()>=256 ?
            min(team.workers,(rows.size()+block-1)/block) : 1;
        scratch.resize(lanes);
        atomic<size_t> next{lanes*block};
        auto solve=[&](size_t id) {
            auto &local=scratch[id];
            local.hits=0;
            for (size_t start=id*block;start<rows.size();start=next.fetch_add(block,memory_order_relaxed)) {
                for (size_t j=start;j<min(rows.size(),start+block);++j) for (auto &b:rows[j]) {
                    bool valid=b.original && !changed.empty();
                    if (valid) for (const auto &group:b.choices()) {
                        for (auto v:group) if (changed[v.factor]) { valid=false; break; }
                        if (!valid) break;
                    }
                    if (valid) {
                        b.solution=b.original->history[step];
                        ++local.hits;
                    } else partition(b,local);
                    if (record) b.history.push_back(b.solution);
                }
            }
        };
        if (lanes>1) team.launch(lanes,solve);
        else solve(0);
        for (auto &local:scratch) reused+=local.hits;
        for (auto &row:rows) for (auto &tile:row)
            for (auto ch:tile.solution) if (ch.factor) ++dict[ch.factor].used;
        bool active = false;
        for (auto &f : dict) {
            f.users = 0.33*f.users + 0.67*f.used;
            active |= f.used > 0;
        }
        return active;
    }
};

Term support(const Term &t) {
    Term pins;
    for (int v : t) pins.push_back(v/2);
    return pins;
}

struct OutputCount {
    Sum fan;
    size_t nodes=0;
};
using OutputCache = vector<OutputCount>;

class Mapper {
    const int k;
    vector<int> depth;
    map<Term,int> products;
    Network gates;
    bool counting=false;

    int emit(const Sum &terms, int output = -1) {
        if (counting) {
            // Shared products still need the same wire IDs and shortening order.
            int level=0;
            for (auto &t:terms) for (int v:t) level=max(level,depth[v/2]+1);
            depth.push_back(level);
            return 2*int(depth.size()-1)+1;
        }
        Term pins;
        for (auto &term : terms) for (int v : term) pins.push_back(v/2);
        sort(pins.begin(),pins.end());
        pins.erase(unique(pins.begin(),pins.end()),pins.end());
        if (int(pins.size()) > k) throw logic_error("overfull LUT");
        vector<string> cubes;
        for (auto &term : terms) {
            string cube(pins.size(),'-');
            for (int v : term) {
                auto j = lower_bound(pins.begin(),pins.end(),v/2)-pins.begin();
                cube[j] = '0'+(v&1);
            }
            cubes.push_back(std::move(cube));
        }
        int level = 0;
        for (int pin : pins) level = max(level,depth[pin]+1);
        gates.push_back({std::move(pins),output,std::move(cubes)});
        depth.push_back(level);
        return 2*int(depth.size()-1)+1;
    }

    int product(Term t) {
        if (t.size() == 1) return t.front();
        sort(t.begin(),t.end());
        auto pos = products.emplace(t,0);
        if (pos.second) pos.first->second = emit({t});
        return pos.first->second;
    }

    // Reduce just enough wires to leave full K-way groups downstream.
    int group_size(int wires) const { return 2+(wires-2)%(k-1); }
    Term shorten(Term t) {
        sort(t.begin(),t.end(),[&](int a, int b) {
            return tie(depth[a/2],a) < tie(depth[b/2],b);
        });
        while (int(t.size()) > k) {
            auto end = t.begin()+group_size(int(t.size()));
            int wire = product(Term(t.begin(),end));
            t.erase(t.begin(),end);
            t.push_back(wire);
        }
        sort(t.begin(),t.end());
        return t;
    }

    struct Bin { Term pins; Sum terms; };
    vector<Bin> group(Sum todo) {
        sort(todo.begin(),todo.end(),[](const Term &a, const Term &b) {
            return a.size() != b.size() ? a.size() < b.size() : a < b;
        });
        vector<Bin> bins;
        while (!todo.empty()) {
            Bin bin{support(todo.back()),{todo.back()}};
            todo.pop_back();
            // Count distinct signals, allowing opposite signs across terms.
            for (;;) {
                tuple<int,int,int> best{-1,0,-1};
                Term winner;
                for (int i = 0; i < int(todo.size()); ++i) {
                    const Term &t = todo[i];
                    int shared = 0;
                    for (int v : t)
                        shared += binary_search(bin.pins.begin(),bin.pins.end(),v/2);
                    if (int(bin.pins.size()+t.size())-shared > k) continue;
                    auto score = make_tuple(shared,int(t.size()),i);
                    if (score <= best) continue;
                    best = score;
                    Term pins = support(t);
                    winner.clear();
                    set_union(bin.pins.begin(),bin.pins.end(),pins.begin(),pins.end(),
                              back_inserter(winner));
                }
                int i = get<2>(best);
                if (i < 0) break;
                bin.pins = std::move(winner);
                bin.terms.push_back(std::move(todo[i]));
                todo.erase(todo.begin()+i);
            }
            bins.push_back(std::move(bin));
        }
        stable_sort(bins.begin(),bins.end(),[](const Bin &a, const Bin &b) {
            return a.pins.size() > b.pins.size();
        });
        return bins;
    }

    // Once shortening is complete, identities and depths determine which
    // single wires get consumed, but only their count affects output area.
    size_t output_count(const Sum &terms) {
        Sum multi;
        int wires=0;
        for (auto &t:terms) {
            if (t.empty()) return 1;
            if (t.size()==1) ++wires;
            else multi.push_back(t);
        }
        auto bins=group(std::move(multi));
        for (auto &bin:bins) {
            wires=max(0,wires-(k-int(bin.pins.size())));
            if (!wires && &bin==&bins.back()) return bins.size();
            ++wires;
        }
        // A constant or a single wire also needs an output gate.
        return bins.size()+max(1,(wires+k-3)/(k-1));
    }

    void output(const Sum &terms, int o) {
        using Wire = pair<int,int>;
        priority_queue<Wire,vector<Wire>,greater<Wire>> wires;
        auto push = [&](int v) { wires.emplace(depth[v/2],v); };
        auto take = [&](Sum &s, int count) {
            while (count-- && !wires.empty()) {
                s.push_back({wires.top().second});
                wires.pop();
            }
        };
        Sum multi;
        for (auto &t : terms) {
            if (t.empty()) { emit({{}},o); return; }
            if (t.size() == 1) push(t[0]);
            else multi.push_back(t);
        }
        auto bins = group(std::move(multi));
        for (auto &bin : bins) {
            take(bin.terms,k-int(bin.pins.size()));
            if (&bin == &bins.back() && wires.empty()) {
                emit(bin.terms,o);
                return;
            }
            push(emit(bin.terms));
        }
        while (int(wires.size()) > k) {
            Sum s;
            take(s,group_size(int(wires.size())));
            push(emit(s));
        }
        Sum s;
        take(s,k);
        emit(s,o);
    }
public:
    Mapper(int width, int k) : k(k), depth(width) {}
    vector<Sum> prepare(const Cover &cover, const vector<Blocks> &rows, int outputs, bool factor, const Snapshot *saved) {
        vector<Sum> fan(outputs);
        size_t row = 0, cursor = 0;
        for (auto &entry : cover) {
            Term t;
            for (auto &b : rows[row++]) {
                if (!factor) {
                    t.insert(t.end(),b.literals.begin(),b.literals.end());
                    continue;
                }
                auto add=[&](unsigned mask) {
                    Term part;
                    for (unsigned m=mask;m;m&=m-1)
                        part.push_back(b.literals[__builtin_ctz(m)]);
                    t.push_back(product(std::move(part)));
                };
                if (saved) {
                    while (unsigned mask=(*saved)[cursor++]) add(mask);
                } else for (auto ch:b.solution) add(ch.mask);
            }
            t = shorten(std::move(t));
            if (t.size() > 1 && entry.second.size() > 1) t = {product(t)};
            for (int o : entry.second) fan[o].push_back(t);
        }
        return fan;
    }
    size_t count(const Cover &cover,const vector<Blocks> &rows,int outputs,bool factor,
                 const OutputCache *base,OutputCache *save,const Snapshot *saved) {
        counting=true;
        size_t inputs=depth.size();
        auto fan=prepare(cover,rows,outputs,factor,saved);
        size_t total=depth.size()-inputs;
        for (int o=0;o<outputs;++o) {
            size_t nodes=base && !base->empty() && (*base)[o].fan==fan[o]
                ? (*base)[o].nodes : output_count(fan[o]);
            total+=nodes;
            if (save) save->push_back({std::move(fan[o]),nodes});
        }
        return total;
    }
    Network run(const Cover &cover,const vector<Blocks> &rows,int outputs,bool factor,const Snapshot *saved) {
        auto fan=prepare(cover,rows,outputs,factor,saved);
        for (int o = 0; o < outputs; ++o) output(fan[o],o);
        return std::move(gates);
    }
};

// Pricing depends on previous choices. Map the independent snapshots
// concurrently, then break equal-size ties in the original pass order.
template<class Visit>
size_t mappings(int k,Factors &factors,const PackingTeam &team,Visit visit) {
    const bool parallel=team.launch && team.workers>1 && factors.rows.size()>=256;
    array<Snapshot,4> saved;
    size_t count=1;
    if (!parallel) visit(0,nullptr);
    for (int step=0;step<=10;++step) {
        double penalty=(step<2 ? 2.2 : step<5 ? 3.0 : 4.3)*(k-1)/5.0;
        if (!factors.update(penalty,step,team)) break;
        if (step!=4 && step!=7 && step!=10) continue;
        if (!parallel) visit(count,nullptr);
        else for (auto &row:factors.rows) for (auto &tile:row) {
            for (auto choice:tile.solution) saved[count].push_back(choice.mask);
            saved[count].push_back(0);
        }
        ++count;
    }
    if (!parallel) return count;
    if (count==1) {visit(0,nullptr); return count;}
    const size_t lanes=min(count,team.workers);
    team.launch(lanes,[&](size_t id) {
        for (size_t pass=id;pass<count;pass+=lanes) visit(pass,&saved[pass]);
    });
    return count;
}

Network map_cover(const Cover &cover,int width,int outputs,int k,Factors &factors,const PackingTeam &team) {
    array<Network,4> candidates;
    const size_t passes=mappings(k,factors,team,[&](size_t pass,const Snapshot *saved) {
        candidates[pass]=Mapper(width,k).run(cover,factors.rows,outputs,pass!=0,saved);
    });
    size_t best=0;
    for (size_t i=1;i<passes;++i)
        if (candidates[i].size()<candidates[best].size()) best=i;
    return std::move(candidates[best]);
}

using MappingCache=array<OutputCache,4>;
size_t count_cover(const Cover &cover,int width,int outputs,int k,Factors &factors,
                   const MappingCache *base,MappingCache *save,const PackingTeam &team) {
    array<size_t,4> costs;
    costs.fill(size_t(-1));
    mappings(k,factors,team,[&](size_t pass,const Snapshot *saved) {
        costs[pass]=Mapper(width,k).count(cover,factors.rows,outputs,pass!=0,
                     base ? &(*base)[pass] : nullptr,save ? &(*save)[pass] : nullptr,saved);
    });
    return *min_element(costs.begin(),costs.end());
}
} // namespace

struct PackingReference::Data {
    int width,outputs,k;
    Factors factors;
    MappingCache cache;
    size_t nodes;
    Data(const Cover &c,int w,int m,int capacity,const PackingTeam &team)
        : width(w),outputs(m),k(capacity),factors(c,nullptr,true),
          nodes(count_cover(c,w,m,k,factors,nullptr,&cache,team)) {}
};
PackingReference::PackingReference(const Cover &c,int w,int m,int k,const PackingTeam &team)
    : data(std::make_shared<Data>(c,w,m,k,team)) {}
size_t PackingReference::baseline() const { return data->nodes; }
size_t PackingReference::size(const Cover &c,size_t *reused,const PackingTeam &team) const {
    Factors factors(c,&data->factors);
    auto nodes=count_cover(c,data->width,data->outputs,data->k,factors,&data->cache,nullptr,team);
    if (reused) *reused=factors.reused;
    return nodes;
}

Network pack(const Cover &cover,int width,int outputs,int k,const PackingTeam &team) {
    Factors factors(cover);
    return map_cover(cover,width,outputs,k,factors,team);
}
} // namespace lut
