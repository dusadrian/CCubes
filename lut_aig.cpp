/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#include "lut_aig.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iterator>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace lut {
namespace {
using namespace std;
using Term = vector<int>;
using Sop = vector<Term>;

// Edges are 2*node + phase. Node zero denotes false. All outputs share
// the same structural hash, including ANDs created by De Morgan's law.
struct Graph {
    struct Gate { int a, b, level; };
    int width;
    vector<Gate> nodes;
    map<pair<int,int>,int> index;
    vector<int> roots;
    map<pair<int,int>,int> pairs;

    int land(int a, int b) {
        if (a > b) swap(a,b);
        if (a == 0 || a == (b^1)) return 0;
        if (a == 1 || a == b) return b;
        auto entry = index.emplace(make_pair(a,b),2*int(nodes.size()));
        if (entry.second)
            nodes.push_back({a,b,1+max(nodes[a/2].level,nodes[b/2].level)});
        return entry.first->second;
    }

    // Combine shallow signals first. Complement both inputs and the
    // result for OR, so no extra node is charged for an inversion.
    int tree(const Term &signals, bool disjunction) {
        using Wire = pair<int,int>;
        priority_queue<Wire,vector<Wire>,greater<Wire>> queue;
        for (int s : signals) queue.emplace(nodes[s/2].level,s^disjunction);
        if (queue.empty()) return disjunction ? 0 : 1;
        while (queue.size() > 1) {
            int a = queue.top().second; queue.pop();
            int b = queue.top().second; queue.pop();
            int c = land(a,b);
            queue.emplace(nodes[c/2].level,c);
        }
        return queue.top().second^disjunction;
    }

    // Use frequent signed pairs from the entire PLA to expose shared
    // conjunctions. Bound pair enumeration for unusually wide products.
    template<class F> static void each_pair(const Term &t, F visit) {
        for (size_t i=0; i<t.size(); ++i)
            for (size_t j=i+1; j<t.size() && j<=i+15; ++j)
                visit(t[i],t[j]);
    }
    Term factor(const Term &t) {
        vector<tuple<int,int,int>> ranked;
        each_pair(t,[&](int a,int b) {
            int uses=pairs.at({a,b});
            if (uses>1) ranked.emplace_back(-uses,a,b);
        });
        sort(ranked.begin(),ranked.end());
        Term rest=t, result;
        for (auto [unused,a,b] : ranked) {
            auto i=lower_bound(rest.begin(),rest.end(),a);
            auto j=lower_bound(rest.begin(),rest.end(),b);
            if (i==rest.end() || *i!=a || j==rest.end() || *j!=b) continue;
            result.push_back(land(a,b));
            rest.erase(j);
            rest.erase(i);
        }
        result.insert(result.end(),rest.begin(),rest.end());
        return result;
    }

    // Factor xA + xB into x(A+B) within an output. The depth limit
    // affects representation only, never which products are retained.
    int sum(Sop terms, int depth=0) {
        if (terms.empty()) return 0;
        map<int,int> frequency;
        for (const auto &t : terms) {
            if (t.empty()) return 1;
            for (int v : t) ++frequency[v];
        }
        int most=1, divisor=0;
        for (auto [v,count] : frequency)
            if (count>most) { most=count; divisor=v; }
        if (divisor && depth<32) {
            Sop yes,no;
            for (auto &t : terms) {
                auto pos=find(t.begin(),t.end(),divisor);
                if (pos==t.end()) no.push_back(std::move(t));
                else {
                    t.erase(pos);
                    yes.push_back(std::move(t));
                }
            }
            int a=land(divisor,sum(std::move(yes),depth+1));
            int b=sum(std::move(no),depth+1);
            return land(a^1,b^1)^1;
        }
        Term products;
        for (const auto &t : terms) products.push_back(tree(t,false));
        return tree(products,true);
    }

    Graph(const Cover &cover,int n,int outputs) : width(n),nodes(n+1) {
        Sop cubes;
        for (const auto &[pattern,cols] : cover) {
            if (int(pattern.size())!=n || pattern.find_first_not_of("01-")!=string::npos)
                throw invalid_argument("invalid input pattern");
            Term &t=cubes.emplace_back();
            for (int i=0;i<n;++i) if (pattern[i]!='-')
                t.push_back(2*(i+1)+(pattern[i]=='0'));
            int users=int(cols.size());
            each_pair(t,[&](int a,int b) { pairs[{a,b}]+=users; });
        }
        vector<Sop> sums(outputs);
        size_t row=0;
        for (const auto &entry : cover) {
            Term t=factor(cubes[row++]);
            for (int o : entry.second) sums.at(o).push_back(t);
        }
        for (auto &s : sums) roots.push_back(sum(std::move(s)));
    }
};

// Leaves are unsigned node IDs. Both polarities use the same LUT pin.
struct Cut {
    array<int,8> leaf{};
    int size=0;
    const int *begin() const { return leaf.data(); }
    const int *end() const { return begin()+size; }
    bool contains(const Cut &b) const {
        return includes(begin(),end(),b.begin(),b.end());
    }
    bool merge(const Cut &a,const Cut &b,int k) {
        auto x=a.begin(),y=b.begin();
        while (x!=a.end() || y!=b.end()) {
            if (size==k) return false;
            if (y==b.end() || (x!=a.end() && *x<*y)) leaf[size++]=*x++;
            else if (x==a.end() || *y<*x) leaf[size++]=*y++;
            else { leaf[size++]=*x++; ++y; }
        }
        return true;
    }
};

struct Mapper {
    static constexpr size_t limit=12;
    struct State {
        vector<Cut> cuts;
        int selected=0, level=0, refs=0;
        double uses=0.0, flow=0.0;
        const Cut &best() const { return cuts[selected]; }
    };
    const Graph &graph;
    int k;
    vector<State> states;
    int area=0;

    Mapper(const Graph &g,int width) : graph(g),k(width),states(g.nodes.size()) {
        for (size_t i=g.width+1;i<states.size();++i) {
            auto gate=g.nodes[i];
            ++states[gate.a/2].uses;
            ++states[gate.b/2].uses;
        }
        for (int root : g.roots) ++states[root/2].uses;
        for (auto &s: states) s.uses=max(1.0,s.uses);
    }
    int level(const Cut &c) const {
        int d=0;
        for (int leaf : c) d=max(d,states[leaf].level);
        return 1+d;
    }
    double flow(const Cut &c) const {
        double cost=1;
        for (int leaf : c) cost+=states[leaf].flow/states[leaf].uses;
        return cost;
    }
    auto rank(const Cut &c) const {
        return make_tuple(flow(c),level(c),c.size,c.leaf);
    }
    void enumerate(int v) {
        const auto g=graph.nodes[v];
        auto &cuts=states[v].cuts;
        // Include each child's singleton cut only in its parent's merges.
        auto options=[&](int id) {
            auto a=states[id].cuts;
            a.push_back(Cut{{id},1});
            return a;
        };
        auto left=options(g.a/2), right=options(g.b/2);
        for (const auto &a:left) for (const auto &b:right) {
            Cut c;
            if (!c.merge(a,b,k)) continue;
            if (any_of(cuts.begin(),cuts.end(),[&](auto &t){return c.contains(t);})) continue;
            cuts.erase(remove_if(cuts.begin(),cuts.end(),[&](auto &t){return t.contains(c);}),cuts.end());
            cuts.push_back(c);
        }
        stable_sort(cuts.begin(),cuts.end(),[&](auto &a,auto &b){return rank(a)<rank(b);});
        if (cuts.size()>limit) cuts.resize(limit);
    }

    // Reference the selected network from every output. Only the first
    // user pays for a LUT, and only the last removal releases its inputs.
    void change(int v,int delta) {
        if (v<=graph.width) return;
        auto &s=states[v];
        s.refs+=delta;
        if (s.refs<0) throw logic_error("invalid cut reference count");
        if (s.refs!=(delta>0 ? 1 : 0)) return;
        area+=delta;
        for (int x:s.best()) change(x,delta);
    }
    void update(int v) {
        auto &s=states[v];
        s.level=level(s.best());
        s.flow=flow(s.best());
    }
    using Levels = vector<vector<int>>;
    void flow_pass(bool initial,const Levels &levels,const AigDispatch &dispatch) {
        auto visit=[&](int v) {
            auto &s=states[v];
            if (initial) enumerate(v);
            for (int j=0;j<int(s.cuts.size());++j)
                if (rank(s.cuts[j])<rank(s.best())) s.selected=j;
            update(v);
        };
        // Cuts can only read the state of strict transitive fanins.
        // Keep per-node enumeration order and the serial recovery order.
        if (levels.empty()) {
            for (int v=graph.width+1;v<int(states.size());++v) visit(v);
        } else for (auto &level:levels) {
            if (level.size()<(initial ? 32u : 256u)) {
                for (int v:level) visit(v);
            } else dispatch(level.size(),[&](size_t j){visit(level[j]);});
        }
        area=0;
        for (auto &s:states) s.refs=0;
        for (int root:graph.roots) change(root/2,1);
        for (auto &s:states) s.uses=(s.uses+max(1,s.refs))*0.5;
    }

    void recover() {
        for (int v=int(states.size())-1;v>graph.width;--v) {
            State &s=states[v];
            if (!s.refs) continue;
            for (int x:s.best()) change(x,-1);
            auto cost=[&](const Cut &c) {
                for (int x:c) change(x,1);
                int used=area;
                for (int x:c) change(x,-1);
                return make_tuple(used,level(c),c.size,c.leaf);
            };
            auto best=cost(s.best());
            for (int j=0;j<int(s.cuts.size());++j) {
                auto score=cost(s.cuts[j]);
                if (score<best) { best=score; s.selected=j; }
            }
            for (int x:s.best()) change(x,1);
        }
        for (int v=graph.width+1;v<int(states.size());++v) update(v);
    }

    AigEstimate run(const AigDispatch &dispatch={}) {
        Levels levels;
        if (dispatch && states.size()>size_t(graph.width)+256) {
            for (int v=graph.width+1;v<int(states.size());++v) {
                size_t depth=graph.nodes[v].level;
                if (levels.size()<=depth) levels.resize(depth+1);
                levels[depth].push_back(v);
            }
        }
        flow_pass(true,levels,dispatch);
        flow_pass(false,levels,dispatch);
        flow_pass(false,levels,dispatch);
        recover();
        recover();
        int counted=0, depth=0;
        for (int v=graph.width+1;v<int(states.size());++v)
            counted+=states[v].refs>0;
        if (counted!=area) throw logic_error("mapping area mismatch");
        // Output wires and complemented edges are free in this model.
        for (int root : graph.roots) depth=max(depth,states[root/2].level);
        return {area,depth,int(states.size())-graph.width-1};
    }
};
} // namespace

AigEstimate estimate_aig(const Cover &cover,int width,int outputs,int k,const AigDispatch &dispatch) {
    if (k<2 || k>8 || width<1 || outputs<1) throw std::invalid_argument("invalid LUT dimensions");
    Graph g(cover,width,outputs);
    return Mapper(g,k).run(dispatch);
}
} // namespace lut
