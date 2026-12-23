/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#include "lut_optimize.hpp"
#include "lut_run.hpp"
#include "lut_worker.hpp"
#include "lut_aig.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <memory>
#include <set>
#include <unordered_map>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace lut {
namespace {
using namespace std;
// A literal is twice its input coordinate plus its phase. A factor is a
// sorted conjunction. The representation never has synthetic PLA inputs.
using Term = vector<int>;
using Sum = set<Term>;
using Design = vector<Sum>;
using Counts = map<Term,int>;
using Cost = long long;

Term decode(const string &p) {
    Term t;
    for (int j=0;j<int(p.size());++j)
        if (p[j]!='-') t.push_back(2*j+(p[j]=='1'));
    return t;
}
Design split(const Cover &c,int m) {
    Design d(m);
    for (auto &[p,cols]:c) {
        auto t=decode(p);
        for (int o:cols) d.at(o).insert(t);
    }
    return d;
}
Cover combine(const Design &d,int n,int changed=-1,const Sum *replacement=nullptr) {
    Cover c;
    for (int o=0;o<int(d.size());++o) for (auto &t:(o==changed ? *replacement : d[o])) {
        string p(n,'-');
        for (int v:t) p[v/2]='0'+(v&1);
        c[p].push_back(o);
    }
    return c;
}
Term difference(const Term &t,const Term &f) {
    Term out;
    set_difference(t.begin(),t.end(),f.begin(),f.end(),back_inserter(out));
    return out;
}
bool contains(const Term &t,const Term &f) {
    return includes(t.begin(),t.end(),f.begin(),f.end());
}
bool insert_lit(Term &t,int v) {
    auto j=lower_bound(t.begin(),t.end(),v&~1);
    if (j!=t.end() && *j/2==v/2) return *j==v;
    t.insert(j,v);
    return true;
}
Cost literals(const Sum &s) {
    Cost w=0;
    for (auto &t:s) w+=t.size();
    return w;
}

// Enumerate divisors up to four literals, bounded to a moving window on
// very wide terms. Recount after extracting a divisor in each subexpression.
template<class F> void each_divisor(const Term &t,F emit) {
    Term f;
    f.reserve(4);
    auto visit=[&](auto &self,int start,int end)->void {
        for (int j=start;j<end;++j) {
            f.push_back(t[j]);
            emit(f);
            if (f.size()<4) self(self,j+1,min(end,j+12));
            f.pop_back();
        }
    };
    visit(visit,0,int(t.size()));
}
template<class Table> void divisors(Table &uses,const Term &t,int change=1) {
    each_divisor(t,[&](const Term &f){uses[f]+=change;});
}
// Factors have at most four nonnegative literal identifiers. Padding
// with -1 preserves the same prefix order as vector<int>, including
// factors containing literal zero. No bits of the identifier are dropped.
using FactorKey=array<int,4>;
FactorKey factor_key(const Term &t) {
    FactorKey k{-1,-1,-1,-1};
    copy(t.begin(),t.end(),k.begin());
    return k;
}
struct BestFactor {
    FactorKey key{-1,-1,-1,-1};
    Cost gain=0;
    void consider(const FactorKey &f,int hits) {
        if (hits<2) return;
        Cost length=find(f.begin(),f.end(),-1)-f.begin();
        Cost value=Cost(hits-1)*length;
        if (value>gain || (value==gain && f<key)) {gain=value; key=f;}
    }
    Term term() const {return Term(key.begin(),find(key.begin(),key.end(),-1));}
};

// Local counts live only for a split or an immutable factor tree. Linear
// probing compares the entire key. A zero delta still occupies its slot.
class LocalCounts {
    struct Slot { FactorKey key{-1,-1,-1,-1}; int hits=0; };
    vector<Slot> slots;
    size_t used=0;
    size_t locate(const FactorKey &key) const {
        uint64_t h=0;
        for (int v:key) h=(h^uint32_t(v))*0x9e3779b97f4a7c15ULL;
        size_t mask=slots.size()-1,i=(h^(h>>32))&mask;
        while (slots[i].key[0]>=0 && slots[i].key!=key) i=(i+1)&mask;
        return i;
    }
    void grow() {
        vector<Slot> next(slots.empty()?16:slots.size()*2);
        slots.swap(next);
        for (auto &s:next) if (s.key[0]>=0) slots[locate(s.key)]=s;
    }
public:
    int &operator[](const Term &term) {
        return add(factor_key(term));
    }
    int &add(const FactorKey &key) {
        if (used*3>=slots.size()*2) grow();
        auto &s=slots[locate(key)];
        if (s.key[0]<0) {s.key=key; ++used;}
        return s.hits;
    }
    int get(const FactorKey &key) const {
        return used ? slots[locate(key)].hits : 0;
    }
    size_t size() const {return used;}
    template<class F> void each(F visit) const {
        for (auto &s:slots) if (s.hits) visit(s.key,s.hits);
    }
};
// A delta may contain negative frequencies. The live dictionary must
// contain positive counts only, including products shared across outputs.
template<class Table=Counts>
Table changed_divisors(const Sum &before,const Sum &after) {
    Table delta;
    auto i=before.begin(),j=after.begin();
    while (i!=before.end() || j!=after.end()) {
        if (j==after.end() || (i!=before.end() && *i<*j)) divisors(delta,*i++,-1);
        else if (i==before.end() || *j<*i) divisors(delta,*j++);
        else { ++i; ++j; }
    }
    return delta;
}
void update_bank(Counts &bank,const Sum &before,const Sum &after) {
    for (auto &[term,change]:changed_divisors(before,after)) if (change) {
        int &hits=bank[term];
        hits+=change;
        if (hits<0) throw logic_error("invalid factor frequency");
        if (!hits) bank.erase(term);
    }
}
void partition_sum(const Sum &s,const Term &best,Sum &yes,Sum &no) {
    for (auto &t:s) {
        if (contains(t,best)) yes.insert(difference(t,best));
        else no.insert(t);
    }
}
// Select the same lexical winner regardless of hash slot order.
Cost split_factor(const Sum &s,int depth,Sum &yes,Sum &no,
                  LocalCounts *saved=nullptr,Term *choice=nullptr) {
    if (s.empty() || s.begin()->empty()) return 0;
    if (s.size()==1 || depth==32) return literals(s);
    LocalCounts uses;
    for (auto &t:s) divisors(uses,t);
    BestFactor result;
    uses.each([&](const FactorKey &key,int hits){result.consider(key,hits);});
    Term best=result.term();
    if (saved) *saved=std::move(uses);
    if (choice) *choice=best;
    if (best.empty()) return literals(s);
    partition_sum(s,best,yes,no);
    return Cost(best.size());
}
Cost factored(const Sum &s,int depth=0) {
    if (s.empty() || s.begin()->empty()) return 0;
    if (s.size()==1 || depth==32) return literals(s);
    // The no branch keeps its terms intact. Only the yes branch needs
    // new divisor windows. Keep pointers into the immutable original sum.
    LocalCounts uses;
    vector<const Term *> live;
    for (auto &t:s) {
        divisors(uses,t);
        live.push_back(&t);
    }
    vector<BestFactor> heap;
    auto lower=[](const BestFactor &a,const BestFactor &b) {
        return a.gain!=b.gain ? a.gain<b.gain : a.key>b.key;
    };
    uses.each([&](const FactorKey &key,int hits) {
        if (hits>=2) heap.emplace_back().consider(key,hits);
    });
    make_heap(heap.begin(),heap.end(),lower);
    Cost cost=0;
    while (depth<32 && live.size()>1 && !heap.empty()) {
        // Stale gains are upper bounds. The first unchanged maximum is
        // the exact winner, including lexical ties.
        pop_heap(heap.begin(),heap.end(),lower);
        auto top=heap.back();
        heap.pop_back();
        BestFactor current;
        current.consider(top.key,uses.get(top.key));
        if (current.gain!=top.gain) {
            if (current.gain) {
                heap.push_back(current);
                push_heap(heap.begin(),heap.end(),lower);
            }
            continue;
        }
        Term f=top.term();
        Sum yes;
        live.erase(remove_if(live.begin(),live.end(),[&](const Term *t) {
            if (!contains(*t,f)) return false;
            divisors(uses,*t,-1);
            yes.insert(difference(*t,f));
            return true;
        }),live.end());
        ++depth;
        cost+=Cost(f.size())+factored(yes,depth);
    }
    for (auto t:live) cost+=t->size();
    return cost;
}

// Immutable snapshot for the active output. Each node uses its own
// residual terms and its own divisor window. A changed winning divisor
// invalidates the subtree below it, even if the gain is unchanged.
Cost branch_cost(const Sum &,Run &,int);
struct FactorTree {
    Sum base;
    LocalCounts counts;
    Term winner;
    Cost cost=0;
    unique_ptr<FactorTree> yes,no;

    FactorTree(Sum s,size_t &budget,int depth=0) : base(std::move(s)) {
        if (!budget || base.size()<2 || base.begin()->empty() || depth==32) {
            cost=factored(base,depth);
            return;
        }
        Sum a,b;
        cost=split_factor(base,depth,a,b,&counts,&winner);
        if (counts.size()>budget) {
            counts=LocalCounts{};
            budget=0;
        } else budget-=counts.size();
        if (winner.empty()) return;
        auto child=[&](Sum &part,unique_ptr<FactorTree> &node) {
            if (!budget || part.empty()) return factored(part,depth+1);
            node=make_unique<FactorTree>(std::move(part),budget,depth+1);
            return node->cost;
        };
        cost+=child(a,yes);
        cost+=child(b,no);
    }

    Term updated_winner(const LocalCounts &delta) const {
        BestFactor best;
        if (!winner.empty()) {
            auto key=factor_key(winner);
            // If the old winner loses uses, any unchanged repeated key
            // could take its place. Otherwise it still dominates them.
            if (delta.get(key)<0) {
                counts.each([&](const FactorKey &f,int h) {
                    if (h>1 && !delta.get(f)) best.consider(f,h);
                });
            } else best.consider(key,counts.get(key)+delta.get(key));
        }
        delta.each([&](const FactorKey &f,int v){best.consider(f,counts.get(f)+v);});
        return best.term();
    }

    Cost score(const Sum &s,int depth=0,Run *run=nullptr) const {
        auto fresh=[&](const Sum &part,int d) {
            return run && run->team_size()>1 && part.size()>=32
                ? branch_cost(part,*run,d) : factored(part,d);
        };
        if (s==base) return cost;
        if (!counts.size() || s.size()<2 || s.begin()->empty()) return fresh(s,depth);
        Term f=updated_winner(changed_divisors<LocalCounts>(base,s));
        if (f.empty()) return literals(s);
        Sum a,b;
        partition_sum(s,f,a,b);
        bool same=f==winner;
        return Cost(f.size())+(same && yes ? yes->score(a,depth+1,run) : fresh(a,depth+1))
                             +(same && no ? no->score(b,depth+1,run) : fresh(b,depth+1));
    }
};
// An independent branch can begin as soon as its parent has split.
// Large splits distribute identical keys to the same reduction task.
// Only the local winners are merged serially, with the original tie rule.
struct FactorWork {
    struct Part {
        Sum terms;
        int depth;
        // One writer per input range followed by one reader per bucket.
        vector<vector<vector<FactorKey>>> ranges;
        vector<BestFactor> winners;
        atomic<size_t> left;
        Part(Sum s,int d,size_t n):terms(std::move(s)),depth(d),
            ranges(n>1?n:0),winners(n>1?min<size_t>(64,n):0),left(n) {}
    };
    struct Task {
        shared_ptr<Part> part;
        size_t index;
        Sum::const_iterator first,last;
        bool reduce=false;
    };
    mutex lock;
    condition_variable ready;
    deque<Task> queue;
    size_t busy=0;
    bool cancelled=false;
    Cost total=0;

    // Small branches keep the serial recursion. Split very large counts
    // into contiguous ranges without copying terms or sharing hash tables.
    static void append(vector<Task> &out,Sum terms,int depth) {
        if (terms.empty()) return;
        size_t n=terms.size()>=128 && depth<32 ? (terms.size()+63)/64 : 1;
        auto p=make_shared<Part>(std::move(terms),depth,n);
        auto begin=p->terms.begin();
        for (size_t i=0;i<n;++i) {
            auto end=begin;
            advance(end,p->terms.size()/n+(i<p->terms.size()%n));
            out.push_back({p,i,begin,end});
            begin=end;
        }
    }
    static Cost process(Task &job,vector<Task> &children) {
        auto &p=*job.part;
        if (p.terms.size()<16 || p.depth==32 || p.terms.begin()->empty())
            return job.index ? 0 : factored(p.terms,p.depth);
        Sum a,b;
        Cost cost;
        if (p.ranges.empty()) {
            cost=split_factor(p.terms,p.depth,a,b);
        } else if (!job.reduce) {
            auto &buckets=p.ranges[job.index];
            buckets.resize(p.winners.size());
            for (auto i=job.first;i!=job.last;++i) each_divisor(*i,[&](const Term &term) {
                auto key=factor_key(term);
                uint32_t h=0;
                for (int v:key) h=(h^uint32_t(v))*2654435761u;
                buckets[(uint64_t(h)*buckets.size())>>32].push_back(key);
            });
            if (p.left.fetch_sub(1,memory_order_acq_rel)==1) {
                p.left.store(p.winners.size(),memory_order_relaxed);
                for (size_t i=0;i<p.winners.size();++i)
                    children.push_back({job.part,i,{},{},true});
            }
            return 0;
        } else {
            if (worker_counts) ++worker_counts->reductions;
            LocalCounts counts;
            for (auto &range:p.ranges)
                for (auto &key:range[job.index]) ++counts.add(key);
            auto &winner=p.winners[job.index];
            counts.each([&](const FactorKey &key,int hits){winner.consider(key,hits);});
            if (p.left.fetch_sub(1,memory_order_acq_rel)!=1) return 0;
            BestFactor best;
            for (auto &v:p.winners)
                if (v.gain>best.gain || (v.gain==best.gain && v.key<best.key)) best=v;
            auto f=best.term();
            if (f.empty()) return literals(p.terms);
            partition_sum(p.terms,f,a,b);
            cost=Cost(f.size());
        }
        append(children,std::move(a),p.depth+1);
        append(children,std::move(b),p.depth+1);
        return cost;
    }
    void consume() {
        unique_lock<mutex> guard(lock);
        try {
            for (;;) {
                if (!cancelled && queue.empty() && busy) {
                    auto start=chrono::steady_clock::now();
                    ready.wait(guard,[&]{return cancelled || !queue.empty() || !busy;});
                    if (worker_counts) worker_counts->wait+=chrono::duration<double>(
                        chrono::steady_clock::now()-start).count();
                }
                if (cancelled || queue.empty()) return;
                auto job=std::move(queue.front());
                queue.pop_front();
                ++busy;
                guard.unlock();
                vector<Task> children;
                if (worker_counts) ++worker_counts->jobs;
                Cost value=process(job,children);
                job.part.reset();
                guard.lock();
                total+=value;
                --busy;
                for (auto &child:children) queue.push_back(std::move(child));
                if (!busy && queue.empty()) ready.notify_all();
                else for (size_t j=1;j<children.size();++j) ready.notify_one();
            }
        } catch (...) {
            if (!guard.owns_lock()) guard.lock();
            cancelled=true;
            ready.notify_all();
            throw;
        }
    }
};
Cost branch_cost(const Sum &s,Run &run,int depth=0) {
    Timer timer("factor_branches");
    FactorWork work;
    vector<FactorWork::Task> first;
    FactorWork::append(first,s,depth);
    for (auto &job:first) work.queue.push_back(std::move(job));
    size_t width=min(size_t(run.team_size()),(s.size()+15)/16);
    run.cooperate(width,[&](size_t){work.consume();});
    return work.total;
}
Cost hybrid(const Sum &s,Run *run=nullptr) {
    Timer t("factor");
    return literals(s)+(run && run->team_size()>1 && s.size()>=32
                        ? branch_cost(s,*run) : factored(s));
}

using Word = uint64_t;
struct Bits : vector<Word> {
    using vector<Word>::vector;
    void set(int i) { (*this)[i/64]|=Word(1)<<(i%64); }
    bool test(int i) const { return ((*this)[i/64]>>(i%64))&1; }
    int count() const {
        int n=0;
        for (Word w:*this) n+=__builtin_popcountll(w);
        return n;
    }
    void add(const Bits &b) { for (size_t j=0;j<size();++j) (*this)[j]|=b[j]; }
    void remove(const Bits &b) { for (size_t j=0;j<size();++j) (*this)[j]&=~b[j]; }
    void keep(const Bits &b) { for (size_t j=0;j<size();++j) (*this)[j]&=b[j]; }
    bool clashes(const Bits &b) const {
        for (size_t j=0;j<size();++j) if ((*this)[j]&b[j]) return true;
        return false;
    }
    int common(const Bits &b) const {
        int n=0;
        for (size_t j=0;j<size();++j) n+=__builtin_popcountll((*this)[j]&b[j]);
        return n;
    }
    template<class F> void each(F f) const {
        for (int i=0;i<int(size());++i)
            for (Word w=(*this)[i];w;w&=w-1) f(64*i+__builtin_ctzll(w));
    }
};

struct Care {
    int n,k,words;
    Bits all;
    vector<Bits> x,on,off;
    Care(const map<string,string> &points,const vector<int> &outputs,int width)
        : n(int(points.begin()->first.size())),k(width),words(int((points.size()+63)/64)),
          all(words),x(2*n,Bits(words)),on(outputs.size(),Bits(words)),off(on) {
        int r=0;
        for (auto &[p,y]:points) {
            all.set(r);
            for (int v=0;v<n;++v) x[2*v+(p[v]=='1')].set(r);
            for (int o=0;o<int(outputs.size());++o) {
                char b=y[outputs[o]];
                if (b!='-') (b=='1'?on:off)[o].set(r);
            }
            ++r;
        }
    }
    Bits hit(const Term &t) const {
        Bits h=all;
        for (int v:t) h.keep(x[v]);
        return h;
    }
    Bits covered(const Sum &s) const {
        Bits h(words);
        for (auto &t:s) h.add(hit(t));
        return h;
    }
    Bits need(const Sum &outside,int o) const {
        Bits r=on[o];
        r.remove(covered(outside));
        return r;
    }
    bool valid(const Sum &s,int o) const {
        Timer timer("validate_sum");
        auto h=covered(s);
        return !h.clashes(off[o]) && h.common(on[o])==on[o].count();
    }
    void check(const Design &d) const {
        for (int o=0;o<int(d.size());++o)
            if (!valid(d[o],o)) throw logic_error("invalid optimized LUT cover");
    }
};


// Recovery has covered all required rows. Each removal updates the
// provider counts before the next term in the original stable order.
void remove_redundant(const Care &p,int o,Sum &s) {
    Timer timer("redundancy");
    vector<Term> order(s.begin(),s.end());
    stable_sort(order.begin(),order.end(),[](auto &a,auto &b){return a.size()>b.size();});
    vector<size_t> providers(size_t(p.words)*64);
    vector<Bits> masks;
    masks.reserve(order.size());
    for (auto &t:order) {
        auto &h=masks.emplace_back(p.hit(t));
        h.keep(p.on[o]);
        h.each([&](int r){++providers[r];});
    }
    for (size_t i=0;i<order.size();++i) {
        bool needed=false;
        masks[i].each([&](int r){if (providers[r]==1) needed=true;});
        if (!needed) {
            s.erase(order[i]);
            masks[i].each([&](int r){--providers[r];});
        }
    }
}
// Worker slots are private. Only the coordinator commits results.
template<class F>
void distribute(Run *run,const char *stage,size_t n,F work) {
    if (run) run->parallel(stage,n,work);
    else for (size_t j=0;j<n;++j) work(j);
}

struct PrivateRows {
    Bits single,missing;
    PrivateRows(const Care &p,int o,const vector<Term> &terms)
        : single(p.words),missing(p.on[o]) {
        for (const auto &t:terms) {
            auto h=p.hit(t);
            for (int w=0;w<p.words;++w) {
                single[w]=(single[w]&~h[w]) | (missing[w]&h[w]);
                missing[w]&=~h[w];
            }
        }
    }
    Bits need(const Care &p,const Term &t) const {
        auto h=p.hit(t);
        h.keep(single);
        h.add(missing);
        return h;
    }
};

// Generate additional columns around the private ON rows of expensive
// products. At each step retain as many required rows as possible per
// unit of literal cost while separating the remaining negatives. Reprice
// reusable conjunctions from the current scalar cover, then try every
// resulting column in the weighted chart. This is heuristic pricing.
size_t price_columns(const Care &p,int o,const Sum &seed,const Counts &uses,Sum &unique,Run *run) {
    size_t initial=unique.size();
    const vector<Term> terms(seed.begin(),seed.end());
    const PrivateRows rows(p,o,terms);
    vector<vector<Term>> priced(terms.size());
    distribute(run,"scalar_price",terms.size(),[&](size_t index) {
        const auto &t=terms[index];
        Bits required=rows.need(p,t);
        if (!required.count()) return;
        int anchor=-1;
        required.each([&](int r){if (anchor<0) anchor=r;});
        for (int mode:{0,1}) {
            Bits negatives=p.off[o],positives=p.on[o];
            Term column;
            while (negatives.count()) {
                int best=-1;
                double best_score=-1;
                for (int j=0;j<p.n;++j) {
                    int v=2*j+int(p.x[2*j+1].test(anchor));
                    int removes=negatives.count()-negatives.common(p.x[v]);
                    if (!removes) continue;
                    if (!mode && required.common(p.x[v])!=required.count()) continue;
                    int keep=positives.common(p.x[v]);
                    double price=2;
                    if (mode) for (int q:column) {
                        if (uses.count({min(v,q),max(v,q)})) {price=1;break;}
                    }
                    double score=double(removes)*keep/price;
                    if (score>best_score) {best=v; best_score=score;}
                }
                if (best<0) break;
                insert_lit(column,best);
                negatives.keep(p.x[best]);
                positives.keep(p.x[best]);
            }
            if (negatives.count()) continue;
            auto order=column;
            for (int v:order) {
                auto next=difference(column,{v});
                if (!p.hit(next).clashes(p.off[o])) column=std::move(next);
            }
            priced[index].push_back(std::move(column));
        }
    });
    for (auto &slot:priced)
        for (auto &t:slot) unique.insert(std::move(t));
    return unique.size()-initial;
}

// Re-solve the retained IPC chart with a literal cost instead of a unit
// charge. One recovery also prices repeated signed factors from the seed.
// Re-cover a residual chart after releasing each selected column in turn.
Sum scalar(const Care &p,int o,const Sum &seed,const vector<string> &columns,
           Run *run=nullptr,Cost seed_cost=-1,Cost *result_cost=nullptr) {
    Timer timer("scalar");
    struct Column { Term term; Bits hit; int width,discount; };
    vector<Column> chart;
    Counts uses;
    for (auto &t:seed) divisors(uses,t);
    Sum unique=seed;
    for (auto &s:columns) unique.insert(decode(s));
    size_t added;
    {
        Timer pricing("price_columns");
        added=price_columns(p,o,seed,uses,unique,run);
    }
    // Fill in lexical chart order. Worker completion order must never
    // determine a gain-to-price tie.
    const vector<Term> terms(unique.begin(),unique.end());
    chart.resize(terms.size());
    const auto &frequencies=uses;
    distribute(run,"scalar_chart",terms.size(),[&](size_t j) {
        const auto &t=terms[j];
        Bits h=p.hit(t);
        if (h.clashes(p.off[o])) return;
        h.keep(p.on[o]);
        if (!h.count()) return;
        int discount=0;
        int own=int(seed.count(t));
        each_divisor(t,[&](const Term &f) {
            if (int(f.size())<=discount) return;
            auto it=frequencies.find(f);
            if (it!=frequencies.end() && it->second>own) discount=int(f.size());
        });
        chart[j]={t,std::move(h),int(t.size()),discount};
    });
    chart.erase(remove_if(chart.begin(),chart.end(),
                [](const Column &c){return c.hit.empty();}),chart.end());
    auto recover=[&](Sum s,int variant) {
        Timer recovery(variant ? "recover_discount" : "recover_width");
        Bits left=p.need(s,o);
        while (left.count()) {
            const Column *best=nullptr;
            int gain=0,price=1;
            for (auto &c:chart) {
                int g=c.hit.common(left);
                int w=max(1,2*c.width-(variant?c.discount:0));
                if (g && (Cost(g)*price>Cost(gain)*w ||
                    (Cost(g)*price==Cost(gain)*w && g>gain))) {
                    gain=g; price=w; best=&c;
                }
            }
            if (!best) throw logic_error("incomplete IPC chart");
            s.insert(best->term);
            left.remove(best->hit);
        }
        remove_redundant(p,o,s);
        return s;
    };
    struct Trial {
        Sum sum;
        Cost wf=0;
    };
    Sum best=seed;
    if (seed_cost<0) seed_cost=hybrid(seed);
    Cost score=seed_cost;
    // A window starts with one immutable incumbent. Only the coordinator
    // touches the cache. Group identical recoveries before scoring misses.
    map<Sum,Cost> cache;
    size_t budget=65536, exact=0, hits=0, duplicates=0, misses=0;
    auto price_trials=[&](Trial *trials,size_t count) {
        vector<size_t> unique,source(count);
        for (size_t j=0;j<count;++j) {
            auto &trial=trials[j];
            source[j]=j;
            if (trial.sum==best) {trial.wf=score; ++exact; continue;}
            auto it=cache.find(trial.sum);
            if (it!=cache.end()) {trial.wf=it->second; ++hits; continue;}
            for (size_t i:unique) if (trials[i].sum==trial.sum) {
                source[j]=i;
                ++duplicates;
                break;
            }
            if (source[j]==j) unique.push_back(j);
        }
        misses+=unique.size();
        auto price=[&](size_t i) {
            auto &trial=trials[unique[i]];
            trial.wf=hybrid(trial.sum);
        };
        if (unique.size()==1) price(0);
        else if (!unique.empty()) distribute(run,"scalar_score",unique.size(),price);
        for (size_t j:unique) {
            auto &trial=trials[j];
            size_t size=1+trial.sum.size()+size_t(literals(trial.sum));
            if (size<=budget) {
                cache.emplace(trial.sum,trial.wf);
                budget-=size;
            }
        }
        for (size_t j=0;j<count;++j) if (source[j]!=j) trials[j].wf=trials[source[j]].wf;
    };
    size_t issued=0,committed=0;
    // Compare in reference order, including both single modes before
    // either pair mode. The two pairs still start from the original base.
    auto consider=[&](Trial *trials,size_t count,size_t position) {
        unsigned accepted=0;
        for (size_t j=0;j<count;++j) {
            auto &trial=trials[j];
            if (trial.wf<score && p.valid(trial.sum,o)) {
                best=std::move(trial.sum);
                score=trial.wf;
                accepted|=1u<<j;
            }
        }
        committed+=count;
        if (run) {
            fprintf(stderr,"LUT_SCALAR_STEP output=%d position=%zu trials=%zu accepted=%u wf=%lld",
                    run->s.outputs.at(o)+1,position,count,accepted,score);
            for (size_t j=0;j<count;++j) fprintf(stderr," %lld",trials[j].wf);
            fprintf(stderr,"\n");
        }
        return accepted!=0;
    };
    vector<Term> order;
    size_t first=0;
    if (run && !run->s.order.empty()) {
        // Rebuild the fixed chart and prices from the original seed above.
        for (auto &x:run->s.order) order.push_back(decode(x));
        best.clear();
        for (auto &x:run->s.best) best.insert(decode(x));
        if (!p.valid(best,o)) throw logic_error("invalid saved scalar cover");
        score=hybrid(best);
        first=run->s.position;
    } else {
        array<Trial,2> cold;
        distribute(run,"scalar_cold",cold.size(),[&](size_t j) {
            cold[j].sum=recover({},int(j));
        });
        price_trials(cold.data(),cold.size());
        issued+=cold.size();
        consider(cold.data(),cold.size(),0);
        order.assign(best.begin(),best.end());
    }
    // A release exposes at most four independent trials. Fill a wider
    // team by looking ahead against the SAME immutable best. Once any
    // position improves it, discard the entire suffix and restart at the
    // very next position (including any previously absent term).
    const size_t width=run ? (size_t(run->team_size())+3)/4 : 1;
    while (first<order.size()) {
        if (first && run && run->due()) {
            auto &s=run->s;
            auto pattern=[&](const Term &t) {
                string x(p.n,'-');
                for (int v:t) x[v/2]='0'+(v&1);
                return x;
            };
            if (s.order.empty()) for (auto &t:order) s.order.push_back(pattern(t));
            s.best.clear();
            for (auto &t:best) s.best.push_back(pattern(t));
            s.position=int(first);
            run->save();
        }
        vector<size_t> positions;
        size_t end=first;
        while (end<order.size() && positions.size()<width) {
            if (best.count(order[end])) positions.push_back(end);
            ++end;
        }
        if (positions.empty()) break;
        size_t count=4*positions.size();
        if (positions.back()+1==order.size()) count-=2;
        vector<Trial> trials(count);
        distribute(run,"scalar_release",count,[&](size_t j) {
            size_t i=positions[j/4];
            Sum outside=best;
            outside.erase(order[i]);
            if (j%4>=2) outside.erase(order[i+1]);
            trials[j].sum=recover(std::move(outside),int(j%2));
        });
        price_trials(trials.data(),count);
        issued+=count;
        first=end;
        for (size_t j=0;j<positions.size();++j) {
            size_t i=positions[j];
            if (consider(&trials[4*j],i+1==order.size()?2:4,i+1)) {
                first=i+1;
                break;
            }
        }
    }
    if (run) fprintf(stderr,"LUT_FACTOR_CACHE output=%d exact=%zu cached=%zu duplicates=%zu evaluated=%zu\n",
                     run->s.outputs.at(o)+1,exact,hits,duplicates,misses);
    if (run) fprintf(stderr,"LUT_SCALAR_TRIALS output=%d issued=%zu committed=%zu discarded=%zu\n",
                     run->s.outputs.at(o)+1,issued,committed,issued-committed);
    fprintf(stderr,"LUT_OPT_SCALAR output=%d chart=%zu priced=%zu products=%zu->%zu WF=%lld->%lld\n",
            o+1,chart.size(),added,seed.size(),best.size(),seed_cost,score);
    if (result_cost) *result_cost=score;
    return best;
}

// A factor is a single pin in the projected truth table. Rebuild the
// truth table of each candidate signal from the original care points.
struct Signal { Term f; Bits value; };
using Pool=vector<Signal>;
// All groups for this output use the same OFF rows and dictionary.
// Bound the pair table and fall back to on-demand masks on wide inputs.
struct PairSignals {
    struct Pair { int a,b,negatives; Bits hit; };
    vector<Pair> pairs;
    bool cached=false;
    PairSignals(const Care &p,const Counts &bank,const Bits &off) {
        size_t total=2*size_t(p.n)*(p.n-1);
        if (total>(8u<<20)/(sizeof(Pair)+sizeof(Word)*p.words)) return;
        cached=true;
        pairs.reserve(total);
        for (int a=0;a<2*p.n;++a) for (int b=2*(a/2+1);b<2*p.n;++b) {
            if (bank.count({a,b})) continue;
            Bits h=p.x[a]; h.keep(p.x[b]);
            pairs.push_back({a,b,h.common(off),std::move(h)});
        }
    }
};
Pool signals(const Care &p,const Counts &bank,const Sum &group,const Bits &need,
             const Bits &off,Trace &trace,const PairSignals *pairs=nullptr) {
    Timer timer("signals");
    Pool pool;
    for (int i=0;i<p.n;++i) pool.push_back({{2*i+1},p.x[2*i+1]});
    vector<char> near(p.x.size());
    for (auto &t:group) for (int v:t) near[v]=1;
    vector<tuple<int,int,Term>> old;
    for (auto &[f,count]:bank) if (f.size()>1) {
        int common=0;
        for (int v:f) common+=near[v];
        if (common) old.emplace_back(-common,-(count-1)*int(f.size()),f);
    }
    partial_sort(old.begin(),old.begin()+min<size_t>(12,old.size()),old.end());
    for (size_t i=0;i<min<size_t>(12,old.size());++i) {
        auto &f=get<2>(old[i]);
        pool.push_back({f,p.hit(f)});
    }
    // Rank previously unseen signed conjunctions by the number of
    // required-ON/OFF pairs they distinguish, including both phases.
    vector<tuple<Cost,Cost,int,int>> novel;
    Cost r=need.count(),z=off.count();
    auto consider=[&](int a,int b,const Bits &h,Cost v) {
        Cost u=h.common(need),sep=u*(z-v)+(r-u)*v;
        if (sep) novel.emplace_back(-sep,-u*(z-v),a,b);
    };
    auto local=[&](int a,int b){return p.n<=96 || near[a] || near[b];};
    if (pairs && pairs->cached) {
        for (auto &q:pairs->pairs) if (local(q.a,q.b)) consider(q.a,q.b,q.hit,q.negatives);
    } else {
        for (int a=0;a<2*p.n;++a) for (int b=2*(a/2+1);b<2*p.n;++b) {
            if (!local(a,b) || bank.count({a,b})) continue;
            Bits h=p.x[a]; h.keep(p.x[b]);
            consider(a,b,h,h.common(off));
        }
    }
    size_t limit=min<size_t>(12,novel.size());
    partial_sort(novel.begin(),novel.begin()+limit,novel.end());
    for (size_t j=0;j<limit;++j) {
        Term f{get<2>(novel[j]),get<3>(novel[j])};
        pool.push_back({f,p.hit(f)});
        ++trace.novel;
    }
    return pool;
}

// For each private ON row keep just the OFF rows that still have the
// same projection. The test for an individual support is exact. Beam
// pruning limits which supports are tried, never the validity check.
vector<Term> supports(const Pool &pool,const Bits &need,const Bits &off,int k) {
    Timer timer("support");
    vector<int> rows;
    need.each([&](int r){rows.push_back(r);});
    // Rows with the same projection share one OFF mask. Cache the mask
    // cardinality once per class and discard already separated classes.
    struct Class { vector<int> rows; Bits off; int count; };
    using Classes=vector<Class>;
    struct State { Term pins; Classes groups; };
    int negatives=off.count();
    if (!negatives || rows.empty()) return {{}};
    vector<State> beam{{{},{{rows,off,negatives}}}};
    auto extend=[](const Classes &groups,const Bits &v) {
        Classes out;
        for (auto &g:groups) {
            vector<int> side[2];
            for (int r:g.rows) side[v.test(r)].push_back(r);
            for (int bit=0;bit<2;++bit) if (!side[bit].empty()) {
                Bits h=g.off;
                if (bit) h.keep(v); else h.remove(v);
                int count=h.count();
                if (count) out.push_back({std::move(side[bit]),std::move(h),count});
            }
        }
        return out;
    };
    vector<Term> found;
    for (int pos=0;pos<k && !beam.empty();++pos) {
        // Two distinct equal-sized parents can make a common child only
        // when each has one pin missing from the other. Suppress that
        // extension for the later parent, preserving first occurrence.
        using Entry=tuple<Cost,Term,int,int>;
        vector<Entry> next;
        next.reserve(12);
        vector<char> skip(pool.size());
        Entry trial;
        auto &[left,s,parent,pin]=trial;
        s.reserve(size_t(pos)+1);
        for (int i=0;i<int(beam.size());++i) {
            const auto &state=beam[i];
            fill(skip.begin(),skip.end(),0);
            for (int j:state.pins) skip[j]=1;
            for (int h=0;h<i;++h) {
                auto missing=difference(beam[h].pins,state.pins);
                if (missing.size()==1) skip[missing.front()]=1;
            }
            for (int j=0;j<int(pool.size());++j) {
                if (skip[j]) continue;
                left=0;
                const Bits &v=pool[j].value;
                for (auto &g:state.groups) {
                    Cost ones=0;
                    for (int r:g.rows) ones+=v.test(r);
                    int agree=g.off.common(v);
                    left+=ones*agree+(Cost(g.rows.size())-ones)*(g.count-agree);
                }
                if (left && (!found.empty() || (next.size()==12 && left>get<0>(next.front()))))
                    continue;
                s=state.pins;
                s.insert(lower_bound(s.begin(),s.end(),j),j);
                if (!left) {
                    found.push_back(s);
                    if (found.size()==5) return found;
                    continue;
                }
                parent=i;
                pin=j;
                // Keep exactly the first twelve entries of the former
                // partial sort, including its lexical tie breakers.
                if (next.size()<12) next.push_back(trial);
                else {
                    if (!(trial<next.front())) continue;
                    pop_heap(next.begin(),next.end());
                    next.back()=trial;
                }
                push_heap(next.begin(),next.end());
            }
        }
        if (!found.empty()) return found;
        sort_heap(next.begin(),next.end());
        vector<State> keep;
        for (auto &[cost,pins,i,j]:next)
            keep.push_back({pins,extend(beam[i].groups,pool[j].value)});
        beam.swap(keep);
    }
    return found;
}

// Expand both phases. A negative conjunction is a sum of complemented
// inputs. Reject the entire expansion on overflow rather than truncating it.
Sum expand(const Pool &pool,const Term &pins,int value,int mask) {
    Sum out{Term{}};
    for (int j=0;j<int(pins.size());++j) if (mask&(1<<j)) {
        const auto &f=pool[pins[j]].f;
        Sum next;
        for (auto t:out) {
            if (value&(1<<j)) {
                bool ok=true;
                for (int v:f) if (!insert_lit(t,v)) {ok=false; break;}
                if (ok) next.insert(t);
            } else for (int v:f) {
                auto q=t;
                if (insert_lit(q,v^1)) next.insert(std::move(q));
            }
        }
        if (next.size()>128) return {};
        out.swap(next);
    }
    return out;
}

vector<Sum> replacements(const Care &p,const Pool &pool,const Term &pins,
                         const Bits &need,const Bits &off) {
    Timer timer("replacements");
    int size=1<<pins.size();
    auto address=[&](int row) {
        int a=0;
        for (int i=0;i<int(pins.size());++i)
            if (pool[pins[i]].value.test(row)) a|=1<<i;
        return a;
    };
    set<int> ones,zeros;
    need.each([&](int r){ones.insert(address(r));});
    off.each([&](int r){zeros.insert(address(r));});
    struct Choice { Sum cubes; Bits hit; int width; };
    vector<Choice> choices;
    set<pair<int,int>> visited;
    for (int val:ones) for (int mask=0;mask<size;++mask) {
        int a=val&mask;
        if (!visited.emplace(a,mask).second) continue;
        int forced=0;
        bool legal=true;
        for (int z:zeros) {
            int diff=(z^a)&mask;
            if (!diff) {legal=false; break;}
            if (!(diff&(diff-1))) forced|=diff;
        }
        if (!legal || forced!=mask) continue;
        Sum terms=expand(pool,pins,a,mask);
        if (terms.empty()) continue;
        Bits h=p.covered(terms);
        if (h.clashes(off)) throw logic_error("invalid projected implicant");
        choices.push_back({std::move(terms),std::move(h),__builtin_popcount(unsigned(mask))});
    }
    vector<Sum> result;
    for (int mode:{0,1}) {
        Bits left=need;
        Sum selected;
        while (left.count()) {
            const Choice *best=nullptr;
            int gain=0;
            Cost cost=1;
            for (auto &c:choices) {
                Cost w=mode?c.width:0;
                if (!mode) for (auto &t:c.cubes) if (!selected.count(t)) w+=t.size();
                w=max<Cost>(1,w);
                int g=left.common(c.hit);
                if (g && (g*cost>gain*w || (g*cost==gain*w && g>gain))) {
                    gain=g; cost=w; best=&c;
                }
            }
            if (!best) break;
            left.remove(best->hit);
            selected.insert(best->cubes.begin(),best->cubes.end());
        }
        if (!left.count() && (result.empty() || result.front()!=selected))
            result.push_back(std::move(selected));
    }
    return result;
}

// Build a disjoint partition of each product for local support estimates.
// Opposite primary phases use the same pin. Factor identities are signed.
struct Partition {
    struct Divisor { int frequency,id; Term term; };
    vector<Divisor> factors;
    explicit Partition(const Counts &bank,int n) {
        for (auto &[f,h]:bank) if (f.size()>1 && h>1)
            factors.push_back({h,n+int(factors.size()),f});
        stable_sort(factors.begin(),factors.end(),[](auto &a,auto &b){
            return (a.frequency-1)*(a.term.size()-1)>(b.frequency-1)*(b.term.size()-1);
        });
    }
    Term pins(Term t) const {
        Term s;
        for (auto &f:factors) {
            if (t.size()<2) break;
            if (contains(t,f.term)) {
                s.push_back(f.id);
                t=difference(t,f.term);
            }
        }
        for (int v:t) s.push_back(v/2);
        sort(s.begin(),s.end());
        return s;
    }
};
Term unite(const Term &a,const Term &b) {
    Term t;
    set_union(a.begin(),a.end(),b.begin(),b.end(),back_inserter(t));
    return t;
}
// Cardinality of the sorted multiset union without building it.
size_t union_size(const Term &a,const Term &b) {
    size_t i=0,j=0,n=a.size()+b.size();
    while (i<a.size() && j<b.size()) {
        if (a[i]<b[j]) ++i;
        else if (b[j]<a[i]) ++j;
        else {--n; ++i; ++j;}
    }
    return n;
}
Term variables(Term t) {
    for (int &v:t) v/=2;
    return t;
}
int disjoint(vector<Term> pins,int k) {
    stable_sort(pins.begin(),pins.end(),[](auto &a,auto &b){return a.size()>b.size();});
    vector<Term> bins;
    int wide=0;
    for (auto &t:pins) {
        if (int(t.size())>k) {wide+=(int(t.size())+k-3)/(k-1); continue;}
        int best=-1,size=k+1;
        for (int j=0;j<int(bins.size());++j) {
            int used=int(union_size(bins[j],t));
            if (used<size) {size=used; best=j;}
        }
        if (best<0) bins.push_back(t);
        else bins[best]=unite(bins[best],t);
    }
    int groups=wide+int(bins.size());
    return groups+(groups? (groups+k-3)/(k-1):0);
}
vector<Sum> neighborhoods(const Sum &s,const Partition &part,int k,Run *run) {
    vector<Term> ts(s.begin(),s.end()),raw,res;
    for (auto &t:ts) {raw.push_back(variables(t)); res.push_back(part.pins(t));}
    using Key=tuple<int,int,int,int>;
    vector<Key> pairs(ts.empty()?0:ts.size()*(ts.size()-1)/2);
    vector<pair<int,int>> singles;
    for (int i=0;i<int(ts.size());++i) singles.emplace_back(-int(ts[i].size()),i);
    // Each triangular row owns a disjoint slice. Start the longest rows
    // first, then apply the same total ordering and group limits as before.
    distribute(run,"neighborhoods",ts.empty()?0:ts.size()-1,[&](size_t row) {
        int i=int(ts.size()-1-row), w=int(ts[i].size());
        size_t start=size_t(i)*(i-1)/2;
        for (int j=0;j<i;++j) {
            int u=int(min(union_size(raw[i],raw[j]),union_size(res[i],res[j])));
            pairs[start+j]={max(0,u-k),u-w-int(ts[j].size()),j,i};
        }
    });
    sort(pairs.begin(),pairs.end());
    sort(singles.begin(),singles.end());
    vector<Sum> groups;
    set<Sum> seen;
    auto add=[&](const Sum &g) {
        if (groups.size()<32 && seen.insert(g).second) groups.push_back(g);
    };
    for (auto [unused,i]:singles) if (groups.size()<8) add({ts[i]});
    for (size_t q=0;q<min<size_t>(16,pairs.size());++q) {
        auto [a,b,i,j]=pairs[q];
        add({ts[i],ts[j]});
    }
    for (auto [a,b,i,j]:pairs) {
        if (groups.size()==32) break;
        auto r=unite(raw[i],raw[j]),f=unite(res[i],res[j]);
        int best=-1,size=INT32_MAX;
        for (int h=0;h<int(ts.size());++h) if (h!=i && h!=j) {
            int u=int(min(union_size(r,raw[h]),union_size(f,res[h])));
            if (u<size) {best=h; size=u;}
        }
        if (best>=0) add({ts[i],ts[j],ts[best]});
    }
    for (auto [a,b,i,j]:pairs) {
        if (groups.size()==32) break;
        add({ts[i],ts[j]});
    }
    return groups;
}

struct Proposal {
    Sum sum;
    Cost wf;
    int bins,wide;
    auto key() const { return tie(wf,bins,wide); }
};
vector<Proposal> proposals(const Care &p,const Design &d,int o,Cost original,Trace &trace,
                           const Counts &bank,Run *run) {
    Timer timer("proposals");
    const PairSignals pairs(p,bank,p.off[o]);
    const Partition part(bank,p.n);
    const auto &s=d[o];
    // Keep compact replacements until the ordered merge. A replacement
    // removes either one original term or the current neighborhood.
    struct Generated {
        Trace counts;
        vector<Sum> replacements;
    };
    const vector<Term> terms(s.begin(),s.end());
    const PrivateRows rows(p,o,terms);
    const auto groups=neighborhoods(s,part,p.k,run);
    vector<Generated> slots(terms.size()+groups.size());
    distribute(run,"generate",slots.size(),[&](size_t index) {
        auto &out=slots[index];
        if (index<terms.size()) {
            Timer single("single_edits");
            const auto &t=terms[index];
            Bits need=rows.need(p,t);
            int required=need.count();
            if (!required) {out.replacements.emplace_back(); return;}
            for (int v:t) {
                auto rest=difference(t,{v});
                Bits h=p.hit(rest);
                if (!h.clashes(p.off[o])) out.replacements.push_back({rest});
                h.keep(p.off[o]);
                for (int u=0;u<2*p.n;++u) {
                    if (u==v || h.clashes(p.x[u]) || need.common(p.x[u])!=required) continue;
                    auto trial=rest;
                    if (insert_lit(trial,u)) out.replacements.push_back({trial});
                }
            }
            return;
        }
        Sum outside=s;
        auto &g=groups[index-terms.size()];
        for (auto &t:g) outside.erase(t);
        ++out.counts.groups;
        auto need=p.need(outside,o);
        if (!need.count()) {out.replacements.emplace_back(); return;}
        Pool pool=signals(p,bank,g,need,p.off[o],out.counts,&pairs);
        auto choices=supports(pool,need,p.off[o],p.k);
        if (!choices.empty()) ++out.counts.feasible;
        for (auto &pins:choices)
            for (auto &repl:replacements(p,pool,pins,need,p.off[o])) {
                ++out.counts.projected;
                out.replacements.push_back(std::move(repl));
            }
    });

    vector<Proposal> edits;
    set<Sum> seen;
    // Retain the first occurrence in serial traversal order. Validity
    // depends only on the resulting sum, so duplicates share its check.
    for (size_t j=0;j<slots.size();++j) {
        auto &slot=slots[j];
        trace.groups+=slot.counts.groups;
        trace.novel+=slot.counts.novel;
        trace.feasible+=slot.counts.feasible;
        trace.projected+=slot.counts.projected;
        if (slot.replacements.empty()) continue;
        Sum outside=s;
        if (j<terms.size()) outside.erase(terms[j]);
        else for (auto &t:groups[j-terms.size()]) outside.erase(t);
        for (auto &repl:slot.replacements) {
            Sum next=outside;
            next.insert(repl.begin(),repl.end());
            if (next!=s && seen.insert(next).second)
                edits.push_back({std::move(next),0,0,0});
        }
    }
    // Each edit shares most terms with the incumbent. Pin assignments
    // remain valid only while this output's partition stays frozen.
    const auto pin_cache=[&]() {
        map<Term,Term> pins;
        for (auto &t:s) pins.emplace(t,part.pins(t));
        return pins;
    }();
    auto price_bins=[&](Proposal &edit) {
        Timer offer_timer("offer");
        vector<Term> raw,res;
        for (auto &t:edit.sum) {
            raw.push_back(variables(t));
            auto hit=pin_cache.find(t);
            if (hit==pin_cache.end()) res.push_back(part.pins(t));
            else res.push_back(hit->second);
            if (int(t.size())>p.k) edit.wide+=(int(t.size())-2)/(p.k-1);
        }
        edit.bins=min(disjoint(std::move(raw),p.k),disjoint(std::move(res),p.k));
    };
    // Limit retained divisor entries across the tree of this output.
    // Uncached subtrees still use the complete recursive calculation.
    size_t budget=65536;
    unique_ptr<FactorTree> tree;
    if (edits.size()>1) {
        Timer timer("factor_index");
        tree=make_unique<FactorTree>(s,budget);
    }
    distribute(run,"price_edits",edits.size(),[&](size_t j) {
        auto &edit=edits[j];
        if (p.valid(edit.sum,o)) {
            price_bins(edit);
            Timer timer("factor");
            edit.wf=literals(edit.sum)+(tree ? tree->score(edit.sum) : factored(edit.sum));
        }
        else edit.bins=-1;
    });
    edits.erase(remove_if(edits.begin(),edits.end(),
                [](const Proposal &edit){return edit.bins<0;}),edits.end());
    auto order=[](const Proposal &a,const Proposal &b){return a.key()<b.key();};
    stable_sort(edits.begin(),edits.end(),order);
    // Assemble compatible edits against one frozen factorization. Checking
    // the entire updated sum also catches conflicts of order three or more.
    Sum batch=s;
    Cost cost=original;
    for (auto &edit:edits) {
        if (edit.wf>original) break;
        Sum trial=batch;
        bool ok=true;
        for (auto &t:s) if (!edit.sum.count(t) && !trial.erase(t)) {ok=false; break;}
        if (!ok) continue;
        for (auto &t:edit.sum) if (!s.count(t)) trial.insert(t);
        if (trial==batch) continue;
        bool priced=trial==edit.sum;
        if (!priced && !p.valid(trial,o)) continue;
        Cost score=priced ? edit.wf : hybrid(trial,run);
        if (score<=cost) {batch=std::move(trial); cost=score;}
    }
    if (batch!=s && p.valid(batch,o) && seen.insert(batch).second) {
        edits.push_back({std::move(batch),cost,0,0});
        price_bins(edits.back());
    }
    stable_sort(edits.begin(),edits.end(),order);
    trace.edits+=edits.size();
    if (edits.size()>12) edits.resize(12);
    return edits;
}

// Count a signed pair once per output. A pair seen in d outputs costs
// d-1. The omitted output is inserted last when ranking a local edit.
// Keep only pairs that actually occur, including those in direct outputs.
struct PairCost {
    unordered_map<uint64_t,size_t> last;
    size_t repeated=0, owner=0;

    void add(const Sum &sum) {
        ++owner;
        for (const auto &t:sum) for (size_t j=1;j<t.size();++j)
            for (size_t i=0;i<j;++i) {
                uint64_t key=(uint64_t(t[i])<<32) | uint32_t(t[j]);
                auto &seen=last[key];
                if (seen==owner) continue;
                if (seen) ++repeated;
                seen=owner;
            }
    }
    PairCost(const Design &d,const Cover &fixed,int omit=-1) {
        map<int,Sum> direct;
        for (const auto &[pattern,pins]:fixed)
            for (int pin:pins) direct[pin].insert(decode(pattern));
        for (const auto &entry:direct) add(entry.second);
        for (int j=0;j<int(d.size());++j) if (j!=omit) add(d[j]);
    }
    size_t with(const Sum &s) {
        // Only pairs already seen outside this output can add cost.
        ++owner;
        size_t total=repeated;
        for (const auto &t:s) for (size_t j=1;j<t.size();++j)
            for (size_t i=0;i<j;++i) {
                auto it=last.find((uint64_t(t[i])<<32) | uint32_t(t[j]));
                if (it!=last.end() && it->second!=owner) {
                    it->second=owner;
                    ++total;
                }
            }
        return total;
    }
};
const Cover &fixed_outputs(Run *run) {
    static const Cover empty;
    return run ? run->fixed_outputs : empty;
}

using Rank=tuple<Cost,int,size_t,size_t>;
int area_of(const Care &p,const Cover &c,Run *run=nullptr) {
    Timer timer("aig");
    AigDispatch dispatch;
    if (run && run->team_size()>1) dispatch=[&](size_t count,const function<void(size_t)> &visit) {
        constexpr size_t block=16;
        size_t lanes=min(size_t(run->team_size()),(count+block-1)/block);
        atomic<size_t> next{lanes*block};
        run->cooperate(lanes,[&](size_t id) {
            for (size_t i=id*block;i<count;i=next.fetch_add(block,memory_order_relaxed))
                for (size_t j=i;j<min(i+block,count);++j) visit(j);
        },true);
    };
    return estimate_aig(c,p.n,int(p.on.size()),p.k,dispatch).area;
}
// SIZE_MAX means unpriced. It must never participate in a packing tie.
struct PackingScores {
    PackingReference reference;
    atomic<size_t> calls{0}, reused{0};
    PackingScores(const Care &p,const Cover &seed,Run *run=nullptr)
        : reference(seed,p.n,int(p.on.size()),p.k,run ? run->packing_team() : PackingTeam{}) {}
    size_t score(const Cover &c,Run *run=nullptr) {
        Timer timer("pack");
        size_t hits=0;
        auto value=reference.size(c,&hits,run ? run->packing_team() : PackingTeam{});
        ++calls;
        reused+=hits;
        return value;
    }
};

// Index zero is the incumbent. Stable filtering preserves both incumbent
// preference and original proposal order on a tie. AIG and packing always
// see the complete design, including sharing across unchanged outputs.
struct Selection {
    size_t index=0, wf_min=0, aig_min=0, pack_min=0;
    size_t aig_calls=0, pack_calls=0;
    Rank rank;
};
Selection select_edit(const Care &p,const Design &d,int o,Cost old,Rank &rank,
                      const vector<Proposal> &edits,Run *run,PackingScores &packing) {
    Timer timer("rank");
    Selection result;
    vector<Rank> scores(edits.size()+1);
    scores[0]=rank;
    for (size_t j=0;j<edits.size();++j)
        get<0>(scores[j+1])=get<0>(rank)-old+edits[j].wf;
    vector<size_t> live(scores.size());
    iota(live.begin(),live.end(),0);
    auto retain_min=[&](auto value) {
        auto less=[&](size_t a,size_t b){return value(scores[a])<value(scores[b]);};
        auto best=value(scores[*min_element(live.begin(),live.end(),less)]);
        live.erase(remove_if(live.begin(),live.end(),
                    [&](size_t i){return value(scores[i])!=best;}),live.end());
        return live.size();
    };
    result.wf_min=retain_min([](const Rank &r){return get<0>(r);});
    if (live.size()>1) {
        PairCost outside(d,fixed_outputs(run),o);
        vector<size_t> values(scores.size());
        size_t best=SIZE_MAX;
        for (size_t i:live) {
            values[i]=outside.with(i ? edits[i-1].sum : d[o]);
            best=min(best,values[i]);
        }
        live.erase(remove_if(live.begin(),live.end(),
            [&](size_t i){return values[i]!=best;}),live.end());
    }
    vector<Cover> covers(scores.size());
    auto evaluate=[&](const char *stage,auto score) {
        size_t skip=live.front()==0;
        size_t n=live.size()-skip;
        if (n==1) score(live[skip]);
        else if (n) distribute(run,stage,n,[&](size_t j){score(live[j+skip]);});
        return n;
    };
    result.aig_calls=evaluate("aig_ties",[&](size_t i) {
        covers[i]=combine(d,p.n,o,&edits[i-1].sum);
        get<1>(scores[i])=area_of(p,covers[i],live.size()-(live.front()==0)==1 ? run : nullptr);
        get<2>(scores[i])=SIZE_MAX;
        get<3>(scores[i])=covers[i].size();
    });
    result.aig_min=retain_min([](const Rank &r){return get<1>(r);});
    result.pack_min=1;
    if (live.size()>1) {
        if (live.front()==0 && get<2>(rank)==SIZE_MAX)
            get<2>(scores[0])=get<2>(rank)=packing.score(combine(d,p.n),run);
        result.pack_calls=evaluate("pack_ties",[&](size_t i) {
            get<2>(scores[i])=packing.score(covers[i],live.size()-(live.front()==0)==1 ? run : nullptr);
        });
        result.pack_min=retain_min([](const Rank &r){return get<2>(r);});
        retain_min([](const Rank &r){return get<3>(r);});
    }
    result.index=live.front();
    result.rank=scores[result.index];
    return result;
}

// Use the same signed 2..4-literal factors as the proposal bank. Count
// changes over the whole round so cancelled changes do not trigger work.
string focus_outputs(const JointProgress &j,const Design &after) {
    string mask=j.productive;
    auto before=split(j.start,int(after.size()));
    Counts delta;
    for (size_t o=0;o<after.size();++o) if (before[o]!=after[o])
        for (auto &[f,n]:changed_divisors(before[o],after[o])) if (n) delta[f]+=n;
    for (size_t o=0;o<after.size();++o) {
        if (mask[o]=='1' || delta.empty()) continue;
        // A factor changed only by this sum is not a shared opportunity.
        Counts own;
        if (before[o]!=after[o]) own=changed_divisors(before[o],after[o]);
        for (auto &term:after[o]) {
            if (mask[o]=='1') break;
            each_divisor(term,[&](const Term &f){
                auto it=delta.find(f);
                if (it==delta.end() || !it->second) return;
                auto local=own.find(f);
                if (local==own.end() || local->second!=it->second) mask[o]='1';
            });
        }
    }
    // An empty or universal shortlist is a full sweep.
    return mask.find('1')==string::npos || mask.find('0')==string::npos ? "" : mask;
}

bool material_gain(Cost best,Cost value) {
    return value<best && best-value>=best/1000+(best%1000!=0);
}

// Acceptance still uses the complete lexicographic rank. Only a new
// round-end record by at least one part in a thousand resets patience.
bool joint_boundary(Progress &s,const Rank &rank,const Design &design) {
    auto &j=s.joint;
    Cost wf=get<0>(rank), aig=get<1>(rank);
    bool full=j.active.empty(), stop=false;
    size_t visited=full ? design.size() : count(j.active.begin(),j.active.end(),'1');
    const char *reason="initial";
    if (!s.round) {
        j.best_wf=wf;
        j.best_aig=aig;
    } else {
        bool gained=material_gain(j.best_wf,wf) || material_gain(j.best_aig,aig);
        j.best_wf=min(j.best_wf,wf);
        j.best_aig=min(j.best_aig,aig);
        j.weak=gained ? 0 : j.weak+1;
        j.active.clear();
        if (full && !s.improved) {
            reason="no_edit";
            stop=true;
        } else if (gained) reason="gain";
        else if (j.weak==1) {
            j.active=focus_outputs(j,design);
            reason=j.active.empty() ? "weak_full" : "focus";
        } else if (!full) reason="verify_full";
        else {
            reason="patience";
            stop=true;
        }
    }
    j.start.clear();
    j.productive.clear();
    fprintf(stderr,"LUT_PROGRESS round=%d WF=%lld aig=%lld best_WF=%lld best_aig=%lld "
            "weak=%d visited=%zu next=%zu reason=%s\n",s.round,wf,aig,j.best_wf,j.best_aig,
            j.weak,s.round ? visited : 0,stop ? size_t(0) : j.active.empty() ? design.size() :
            size_t(count(j.active.begin(),j.active.end(),'1')),reason);
    return !stop;
}
} // namespace

long long factored_literals(const Cover &cover,int outputs) {
    Cost f=0;
    for (auto &s:split(cover,outputs)) f+=factored(s);
    return f;
}

Cover optimize(const Cover &seed,const Charts &charts,const map<string,string> &care,
               const vector<int> &outputs,int k,Run *run) {
    Progress local;
    auto &s=run ? run->s : local;
    if (!run) s.phase=Seed;
    int m=int(outputs.size());
    auto p=[&]() {
        Timer timer("care_index");
        return Care(care,outputs,k);
    }();
    bool fresh=s.phase==Seed;
    if (fresh) {
        s.incumbent=s.recovered=seed;
        s.phase=Scalar;
        s.next=0;
    }
    Design incumbent=split(s.incumbent,m);
    Design recovered=split(s.recovered,m);
    vector<Cost> wf(m),scalar_wf(m,-1);
    Rank rank;
    unique_ptr<PackingScores> packing;
    {
        Timer timer("pack");
        packing=make_unique<PackingScores>(p,seed,run);
    }
    {
        Timer timer("rank");
        p.check(incumbent);
        for (int o=0;o<m;++o) wf[o]=hybrid(incumbent[o]);
        auto c=combine(incumbent,p.n);
        rank={accumulate(wf.begin(),wf.end(),Cost(0)),area_of(p,c,run),c==seed ? packing->reference.baseline() : SIZE_MAX,c.size()};
    }
    if (run) {
        p.check(recovered);
        if (!fresh) p.check(split(seed,m));
        if (fresh || !s.generation) run->save(true);
        run->times(0,s.round);
    }
    auto commit=[&](Phase phase,int next,int output,const char *stage,
                    const string &choices,bool end=false) {
        s.phase=phase; s.next=next;
        if (run) {
            s.incumbent=combine(incumbent,p.n);
            run->decision(stage,output,choices);
            run->save(false,end);
            run->times(output,s.round);
        }
    };
    TransferSession transfers(care,outputs,k,run ? run->team_size() : 1,
        [&](const char *name,size_t n,const function<void(size_t)> &fn) {
            if (run) run->parallel(name,n,fn,true);
            else for (size_t j=0;j<n;++j) fn(j);
        });
    auto transfer=[&](const Cover &from,bool literals) {
        Timer timer("transfer");
        TransferInfo info;
        auto c=transfers.apply(from,literals,info);
        if (run) fprintf(stderr,"LUT_TRANSFER_CACHE round=%d repeated=%d hits=%zu solves=%zu rechecks=%zu\n",
                         s.round,int(info.repeated),info.hits,info.solves,info.rechecks);
        if (run) fprintf(stderr,"LUT_RECIPIENT_WORK round=%d evaluated=%zu consumed=%zu screened=%zu rejected=%zu\n",
                         s.round,info.evaluated,info.consumed,info.screened,info.rejected);
        if (run && info.windows)
            fprintf(stderr,"LUT_WINDOWS round=%d count=%zu reduced=%zu min=%zu max=%zu\n",
                    s.round,info.windows,info.reduced,info.narrowest,info.widest);
        if (info.index_wall) timer.account("transfer_index",info.index_wall,info.index_cpu);
        if (string(info.status)!="ok") s.limited=true;
        fprintf(stderr,"LUT_TRANSFER round=%d phase=%d status=%s\n",s.round,int(s.phase),info.status);
        return c;
    };
    auto accept=[&](const Rank &next,const char *stage) {
        // Report packing only if it was needed for this comparison. Cached
        // values may legitimately be absent after a checkpoint restore.
        string detail="not_compared";
        if (get<0>(rank)==get<0>(next) && get<1>(rank)==get<1>(next))
            detail=to_string(get<2>(rank))+"->"+to_string(get<2>(next));
        fprintf(stderr,"LUT_OPT_ACCEPT stage=%s WF=%lld->%lld aig=%d->%d packed=%s\n",
                stage,get<0>(rank),get<0>(next),get<1>(rank),get<1>(next),detail.c_str());
        rank=next;
    };
    // Transfers can change several sums at once. Reuse a scalar score only
    // on exact equality. On resume, missing entries are rebuilt on demand.
    unique_ptr<Counts> bank;
    auto choose=[&](Design candidate,const char *stage,size_t packed=SIZE_MAX) {
        Timer timer("rank");
        if (candidate==incumbent) return false;
        p.check(candidate);
        auto costs=wf;
        Cost total=get<0>(rank);
        for (int o=0;o<m;++o) if (candidate[o]!=incumbent[o]) {
            if (candidate[o]==recovered[o]) {
                if (scalar_wf[o]<0) scalar_wf[o]=hybrid(candidate[o]);
                costs[o]=scalar_wf[o];
            } else costs[o]=hybrid(candidate[o]);
            total+=costs[o]-wf[o];
        }
        if (total>get<0>(rank)) return false;
        auto c=combine(candidate,p.n);
        int area=area_of(p,c,run);
        bool repetition_wins=false;
        if (s.phase==Transfer && total==get<0>(rank)) {
            auto prior=PairCost(incumbent,fixed_outputs(run)).repeated;
            auto trial=PairCost(candidate,fixed_outputs(run)).repeated;
            if (prior<trial) return false;
            repetition_wins=trial<prior;
        }
        if (!repetition_wins && total==get<0>(rank) && area>get<1>(rank)) return false;
        if (total==get<0>(rank) && area==get<1>(rank)) {
            if (get<2>(rank)==SIZE_MAX) get<2>(rank)=packing->score(combine(incumbent,p.n),run);
            if (packed==SIZE_MAX) packed=packing->score(c,run);
        }
        Rank next{total,area,packed,c.size()};
        if (!repetition_wins && next>=rank) return false;
        if (s.phase==Transfer) for (int o=0;o<m;++o)
            if (costs[o]<wf[o] || (area<get<1>(rank) && candidate[o]!=incumbent[o]))
                s.joint.productive[o]='1';
        accept(next,stage);
        if (bank) for (int o=0;o<m;++o) if (incumbent[o]!=candidate[o])
            update_bank(*bank,incumbent[o],candidate[o]);
        incumbent=std::move(candidate);
        wf=std::move(costs);
        return true;
    };
    auto scalar_start=chrono::steady_clock::now();
    auto scalar_cpu=clock();
    int refined=0;
    while (s.phase==Scalar && s.next<m) {
        ++refined;
        int o=s.next;
        recovered[o]=scalar(p,o,incumbent[o],charts.at(o),run,wf[o],&scalar_wf[o]);
        s.order.clear(); s.best.clear(); s.position=0;
        if (run) s.recovered=combine(recovered,p.n);
        commit(o+1==m ? Original : Scalar,o+1==m ? 0 : o+1,outputs[o]+1,
               "scalar",cover_id(s.recovered));
    }
    if (refined) fprintf(stderr,"LUT_SCALAR_TOTAL wall=%.9f cpu=%.9f outputs=%d\n",
            chrono::duration<double>(chrono::steady_clock::now()-scalar_start).count(),
            double(clock()-scalar_cpu)/CLOCKS_PER_SEC,refined);
    if (s.phase==Original) {
        auto original=transfer(seed,false);
        size_t packed=original==seed ? get<2>(rank) : packing->score(original,run);
        // This signature describes the seed vs transfer packing decision.
        {
            Timer time("control");
            const auto &control=packed<get<2>(rank)?original:seed;
            uint64_t signature=14695981039346656037ULL;
            for (auto &[pattern,cols]:control) {
                string mask(m,'0');
                for (int o:cols) mask[o]='1';
                for (char c:pattern+" "+mask+"\n")
                    signature=(signature^uint64_t(c))*1099511628211ULL;
            }
            fprintf(stderr,"LUT_OPT_CONTROL signature=%016llx products=%zu\n",
                    (unsigned long long)signature,control.size());
            fprintf(stderr,"LUT_OPT_SEED products=%zu WF=%lld packed=%zu revised_products=%zu revised_packed=%zu\n",
                    seed.size(),get<0>(rank),get<2>(rank),original.size(),packed);
        }
        choose(split(original,m),"original-transfer",packed);
        commit(Weighted,0,0,"original-transfer",cover_id(original));
    }
    if (s.phase==Weighted) {
        choose(recovered,"weighted-ipc");
        commit(Finish,0,0,"weighted-ipc",cover_id(s.recovered));
    }
    if (s.phase==Finish) {
        auto proposal=transfer(combine(recovered,p.n),false);
        choose(split(proposal,m),"weighted-finish");
        joint_boundary(s,rank,incumbent);
        commit(Between,0,0,"weighted-finish",cover_id(proposal),true);
    }
    // Inclusive time for matched replay. Include the serial transfer,
    // ordered acceptance, checkpoint writes and the confirming round.
    auto joint_start=chrono::steady_clock::now();
    auto joint_cpu=clock();
    bool refining=s.phase!=Done;
    while (s.phase!=Done) {
        if (s.phase==Between) {
            ++s.round;
            s.improved=false;
            s.trace={};
            s.joint.start=combine(incumbent,p.n);
            s.joint.productive.assign(m,'0');
            s.phase=Transfer;
        }
        if (s.phase==Transfer) {
            auto joint=transfer(combine(incumbent,p.n),true);
            s.improved=choose(split(joint,m),"literal-transfer");
            commit(Edit,0,0,"literal-transfer",cover_id(joint));
        }
        if (s.phase!=Edit) throw logic_error("invalid refinement phase");
        // This cache follows committed changes. On resume the incumbent
        // is authoritative, including any completed outputs of this round.
        if (!bank) {
            bank=make_unique<Counts>();
            for (auto &sum:incumbent) for (auto &term:sum) divisors(*bank,term);
        }
        auto &t=s.trace;
        for (int o=s.next;o<m;++o) {
            if (!s.joint.active.empty() && s.joint.active[o]=='0') continue;
            // A periodic save during generation replays the current output.
            // Its incomplete counters must not leak into the committed trace.
            Trace trial_trace=t;
            auto list=proposals(p,incumbent,o,wf[o],trial_trace,*bank,run);
            string choices;
            {
                Timer timer("trace");
                for (auto &edit:list) choices+=cover_id(combine({edit.sum},p.n));
            }
            auto best=select_edit(p,incumbent,o,wf[o],rank,list,run,*packing);
            trial_trace.scored+=list.size();
            if (run) {
                fprintf(stderr,"LUT_SHORTLIST round=%d output=%d total=%zu wf_min=%zu aig_min=%zu "
                        "pack_min=%zu ordered_hashes=%s\n",s.round,outputs[o]+1,list.size()+1,
                        best.wf_min,best.aig_min,best.pack_min,choices.c_str());
                fprintf(stderr,"LUT_RANK_WORK round=%d output=%d edits=%zu aig=%zu pack=%zu "
                        "winner=%zu\n",s.round,outputs[o]+1,list.size(),best.aig_calls,
                        best.pack_calls,best.index);
            }
            t=trial_trace;
            if (best.index) {
                auto &winner=list[best.index-1];
                if (!p.valid(winner.sum,o)) throw logic_error("invalid coordinated edit");
                if (winner.wf<wf[o] || get<1>(best.rank)<get<1>(rank))
                    s.joint.productive[o]='1';
                accept(best.rank,"coordinated");
                wf[o]=winner.wf;
                update_bank(*bank,incumbent[o],winner.sum);
                incumbent[o]=std::move(winner.sum);
                ++t.accepted;
                s.improved=true;
            }
            commit(Edit,o+1,outputs[o]+1,"coordinated",digest(choices));
        }
        fprintf(stderr,"LUT_OPT_ROUND round=%d groups=%lld feasible=%lld new_factors=%lld "
                "projected=%lld edits=%lld scored=%lld accepted_outputs=%lld WF=%lld\n",
                s.round,t.groups,t.feasible,t.novel,t.projected,t.edits,t.scored,t.accepted,get<0>(rank));
        commit(joint_boundary(s,rank,incumbent) ? Between : Done,0,0,"round","-",true);
    }
    if (refining) fprintf(stderr,"LUT_JOINT wall=%.9f cpu=%.9f rounds=%d\n",
            chrono::duration<double>(chrono::steady_clock::now()-joint_start).count(),
            double(clock()-joint_cpu)/CLOCKS_PER_SEC,s.round);
    auto cover=combine(incumbent,p.n);
    Cost w=0;
    for (auto &sum:incumbent) w+=literals(sum);
    Cost f=get<0>(rank)-w;
    if (get<2>(rank)==SIZE_MAX) get<2>(rank)=packing->score(cover,run);
    if (run) fprintf(stderr,"LUT_PACK_CACHE calls=%zu reused_partitions=%zu\n",
                     packing->calls.load(),packing->reused.load());
    fprintf(stderr,"LUT_OPT_FINAL W=%lld F=%lld aig=%d packed=%zu products=%zu\n",
            w,f,get<1>(rank),get<2>(rank),cover.size());
    return cover;
}
} // namespace lut
