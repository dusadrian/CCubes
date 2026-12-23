/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#include "lut_network.h"
#include "lut_cover.h"
#ifdef CCUBES_DISCOVERY_MPI
extern "C" {
#include "ipc_rwls_mpi.h"
}
#endif
#include "lut_packing.hpp"
#include "lut_optimize.hpp"
#include "lut_polarity.hpp"
#include "lut_run.hpp"
#include <cstdlib>
#include <unistd.h>
#include "file_replace.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace std;
using Columns = vector<int>;
using Mask = uint64_t;
struct Point { const string *x; int y; };
using Points = vector<Point>;
struct Input {
    vector<string> in, out;
    map<string, string> care;
    set<string> names;
};

void require(bool ok, const string &why) {
    if (!ok) throw runtime_error(why);
}

int number(const string &s) {
    int v = 0;
    auto r = from_chars(s.data(), s.data()+s.size(), v);
    require(r.ec == errc() && r.ptr == s.data()+s.size() && v >= 0, "invalid PLA count");
    return v;
}

// Only explicit binary care points permit free completion of missing addresses.
Input read_points(const char *path) {
    ifstream f(path);
    require(f.good(), "cannot open input");
    Input data;
    int n = -1, m = -1, count = -1;
    size_t seen = 0;
    bool fr = false, ended = false;
    string line;
    while (getline(f, line)) {
        istringstream stream(line.substr(0, line.find('#')));
        string key;
        if (!(stream >> key)) continue;
        require(!ended, "data after end of PLA");
        vector<string> values;
        for (string s; stream >> s;) values.push_back(s);
        if (key == ".e" || key == ".end") {
            require(values.empty(), "invalid end directive");
            ended = true;
        } else if (key == ".ilb" || key == ".ob") {
            auto &labels = key == ".ilb" ? data.in : data.out;
            require(labels.empty() && !values.empty(), "invalid labels");
            labels = values;
        } else if (key == ".i" || key == ".o" || key == ".p") {
            int &v = key == ".i" ? n : key == ".o" ? m : count;
            require(v < 0 && values.size() == 1, "invalid dimensions");
            v = number(values.front());
        } else if (key == ".type") {
            require(!fr && values == vector<string>{"fr"}, "expected .type fr");
            fr = true;
        } else {
            require(n > 0 && m > 0 && key.size() == size_t(n) &&
                    key.find_first_not_of("01") == string::npos && values.size() == 1 &&
                    values[0].size() == size_t(m) && values[0].find_first_not_of("01-") == string::npos,
                    "expected binary input points and 0/1/- output bits");
            ++seen;
            auto &y = data.care.emplace(key, values[0]).first->second;
            for (int i = 0; i < m; ++i) {
                if (values[0][i] == '-') continue;
                require(y[i] == '-' || y[i] == values[0][i], "contradictory care points");
                y[i] = values[0][i];
            }
        }
    }
    require(!f.bad() && fr && n > 0 && m > 0 && seen, "expected nonempty .type fr point PLA");
    require(count < 0 || seen == size_t(count), "incorrect .p count");
    auto ports = [&](vector<string> &labels, int size, char prefix) {
        if (labels.empty()) {
            size_t width = to_string(size-1).size();
            for (int i = 0; i < size; ++i) {
                string idx = to_string(i);
                labels.push_back(prefix + string(width-idx.size(), '0') + idx);
            }
        }
        require(labels.size() == size_t(size), "wrong number of labels");
        for (auto &s : labels)
            require(s[0] != '.' && s.find('\\') == string::npos && data.names.insert(s).second,
                    "invalid or duplicate BLIF port");
    };
    ports(data.in, n, 'x');
    ports(data.out, m, 'z');
    return data;
}

int project(const Point &p, const Columns &cols) {
    int key = 0;
    for (int j : cols) key = 2*key + ((*p.x)[j] == '1');
    return key;
}

struct Table {
    Columns cols;
    vector<int> value; // -1 means either completion is legal
    explicit Table(Columns c) : cols(std::move(c)), value(1u << cols.size(), -1) {}
    bool set(int key, int bit) {
        if (value[key] != -1 && value[key] != bit) return false;
        value[key] = bit;
        return true;
    }
};

optional<Table> project_table(const Points &rows, const Columns &cols) {
    Table t(cols);
    for (auto &p : rows) if (!t.set(project(p, cols), p.y)) return nullopt;
    return t;
}

// A support hits the XOR of every oppositely labelled pair. Enumerate sorted
// prefixes, then solve the final two positions by intersecting unhit masks.
struct SupportSearch {
    vector<Mask> scratch[8];
    size_t budget;
    static Mask first(Mask x) { return x & -x; }
    Mask visit(int left, int n, Mask available) {
        if (!n) return first(available);
        if (!budget) return 0;
        --budget;
        auto *in = scratch[left-2].data();
        if (left == 2) {
            for (Mask choices = in[0] & available; choices; choices &= choices-1) {
                Mask a = first(choices), b = available;
                for (int j = 1; j < n && b; ++j) if (!(a & in[j])) b &= in[j];
                if (b) return a | first(b);
            }
            return 0;
        }
        auto *out = scratch[left-3].data();
        while (budget && __builtin_popcountll(available) >= left) {
            Mask a = first(available);
            available ^= a;
            int remaining = 0;
            for (int i = 0; i < n; ++i) {
                out[remaining] = in[i];
                remaining += !(a & in[i]);
            }
            Mask rest = visit(left-1, remaining, available);
            if (rest) return rest | a;
        }
        return 0;
    }
    optional<Table> run(const Points &rows, int n, int k, size_t work) {
        budget = work;
        vector<Mask> on, off;
        for (auto &p : rows) {
            Mask x = 0;
            for (int j = 0; j < n; ++j) x |= Mask((*p.x)[j] == '1') << j;
            (p.y ? on : off).push_back(x);
        }
        auto &diff = scratch[k-2];
        for (Mask x : on) for (Mask y : off) diff.push_back(x ^ y);
        sort(diff.begin(), diff.end(), [](Mask a, Mask b) {
            return __builtin_popcountll(a) < __builtin_popcountll(b);
        });
        for (int i = 0; i < k-2; ++i) scratch[i].resize(diff.size());
        Mask mask = visit(k, int(diff.size()), ~Mask(0) >> (64-n));
        if (!mask) return nullopt;
        Columns support;
        for (int i = 0; i < n; ++i) if ((mask >> i) & 1) support.push_back(i);
        return project_table(rows, support);
    }
};

class Synthesis {
    Input &data;
    const int n, k;
    mt19937 rng{2036};
    int serial = 0;
    using Gate = lut::Gate;
    lut::Run &journal;
    vector<Gate> gates;

    string internal() {
        string s;
        do { s = "lut_" + to_string(++serial); } while (!data.names.insert(s).second);
        return s;
    }

    // Rank candidate address bits by the number of opposing rows left together.
    Columns greedy(const Points &rows, int width, bool diversify) {
        Columns cols;
        vector<int> keys(rows.size());
        for (int level = 0; level < width; ++level) {
            vector<pair<uint64_t,int>> scores;
            for (int j = 0; j < n; ++j) {
                if (find(cols.begin(), cols.end(), j) != cols.end()) continue;
                array<array<uint64_t,2>,256> counts{};
                uint64_t cost = 0;
                for (size_t i = 0; i < rows.size(); ++i) {
                    auto &p = rows[i];
                    auto &c = counts[2*keys[i]+((*p.x)[j]=='1')];
                    cost += c[1-p.y];
                    ++c[p.y];
                }
                scores.emplace_back(cost,j);
            }
            sort(scores.begin(), scores.end());
            int rank = diversify && level < 2 ? int(rng()%min<size_t>(8,scores.size())) : 0;
            int j = scores[rank].second;
            cols.push_back(j);
            if (!scores[rank].first) break;
            for (size_t i = 0; i < rows.size(); ++i)
                keys[i] = 2*keys[i] + ((*rows[i].x)[j]=='1');
        }
        return cols;
    }

    optional<Table> direct(const Points &rows, size_t work) {
        if (rows.empty()) { Table t({}); t.value[0]=0; return t; }
        if (all_of(rows.begin(),rows.end(),[&](const Point &p){return p.y==rows.front().y;}))
            return project_table(rows,{});
        auto cols = greedy(rows, min(n,k), false);
        if (auto t = project_table(rows,cols)) return t;
        if (n <= 64 && rows.size() <= 160)
            return SupportSearch().run(rows,n,k,work);
        for (int trial = 0; trial < 8; ++trial)
            if (auto t = project_table(rows,greedy(rows,min(n,k),true))) return t;
        return nullopt;
    }

    // For a fixed outer address R, rows of opposite labels need opposite
    // child bits. Within a mixed bucket, one anchor per label suffices.
    optional<pair<Table,Table>> cascade(const Points &rows) {
        if (rows.size() > 512) return nullopt;
        set<Columns> tried;
        for (int attempt = 0; attempt < 16; ++attempt) {
            Columns r = greedy(rows,k-1,attempt != 0);
            sort(r.begin(),r.end());
            if (int(r.size()) < k-1 || !tried.insert(r).second) continue;
            vector<array<vector<int>,2>> buckets(1u << r.size());
            for (int i = 0; i < int(rows.size()); ++i)
                buckets[project(rows[i],r)][rows[i].y].push_back(i);
            vector<pair<int,int>> edges;
            for (auto &bucket : buckets) {
                if (bucket[0].empty() || bucket[1].empty()) continue;
                for (int i : bucket[0]) edges.emplace_back(i,bucket[1][0]);
                for (size_t i = 1; i < bucket[1].size(); ++i)
                    edges.emplace_back(bucket[0][0],bucket[1][i]);
            }
            Columns b(n);
            iota(b.begin(),b.end(),0);
            vector<int> address(rows.size()), stack;
            vector<vector<int>> adj(1u << k);
            for (int trial = 0; trial < 48; ++trial) {
                shuffle(b.begin(), b.end(), rng);
                if (n >= 2*k-1 && trial % 2 == 0)
                    stable_partition(b.begin(), b.end(), [&](int j){return !binary_search(r.begin(),r.end(),j);});
                Columns child(b.begin(), b.begin()+k);
                for (size_t i = 0; i < rows.size(); ++i) address[i] = project(rows[i],child);
                for (auto &a : adj) a.clear();
                bool ok = true;
                for (auto [i,j] : edges) {
                    int x = address[i], y = address[j];
                    if (x == y) { ok = false; break; }
                    adj[x].push_back(y);
                    adj[y].push_back(x);
                }
                if (!ok) continue;
                Table g(child);
                for (int v = 0; v < int(adj.size()) && ok; ++v) {
                    if (adj[v].empty() || g.value[v] >= 0) continue;
                    g.value[v] = 0;
                    stack.assign(1,v);
                    while (!stack.empty() && ok) {
                        int u = stack.back();
                        stack.pop_back();
                        for (int w : adj[u]) {
                            if (g.value[w] < 0) stack.push_back(w);
                            if (!g.set(w,1-g.value[u])) { ok=false; break; }
                        }
                    }
                }
                if (!ok) continue;
                Columns parent = r;
                parent.push_back(-1);
                Table h(parent);
                for (size_t i = 0; i < rows.size(); ++i) {
                    int color = g.value[address[i]], key = 2*project(rows[i],r);
                    // Unconstrained child addresses may change during expansion.
                    for (int bit : {0,1}) if (color < 0 || color == bit)
                        require(h.set(key+bit,rows[i].y),"inconsistent decomposition");
                }
                return make_pair(std::move(g),std::move(h));
            }
        }
        return nullopt;
    }

    // Expand each ON address only through local don't-cares or other ON entries.
    void emit(const Table &t, const string &name, const string &child = "") {
        Gate gate{{},name,{}};
        for (int j : t.cols) gate.inputs.push_back(j < 0 ? child : data.in[j]);
        int size = int(t.value.size());
        vector<bool> covered(size);
        for (int x = 0; x < size; ++x) {
            if (t.value[x] != 1 || covered[x]) continue;
            int mask = size-1;
            for (int bit = 1; bit < size; bit *= 2) {
                int trial = mask ^ bit;
                bool valid = true;
                for (int y = 0; y < size; ++y)
                    if (t.value[y] == 0 && !((x^y)&trial)) { valid = false; break; }
                if (valid) mask = trial;
            }
            string pat;
            for (int bit = size/2; bit; bit /= 2)
                pat += !(mask & bit) ? '-' : (x & bit) ? '1' : '0';
            gate.cubes.push_back(pat);
            for (int y = 0; y < size; ++y) if (!((x^y)&mask)) covered[y] = true;
        }
        gates.push_back(std::move(gate));
    }

    bool small(const Points &rows, const string &name) {
        if (auto t = direct(rows,1200000)) {
            emit(*t,name);
            return true;
        }
        if (auto pair = cascade(rows)) {
            string child = internal();
            emit(pair->first,child);
            emit(pair->second,name,child);
            return true;
        }
        return false;
    }

    lut::Cover seed(const Columns &outputs, lut::Charts &charts) const {
        auto &state=journal.s;
        if (state.phase!=lut::Seed) return state.seed;
        lut::Cover cover=state.seed;
        for (size_t index=state.next; index<outputs.size(); ++index) {
            int o=outputs[index];
            {
                lut::Timer timer("seed");
                fprintf(stderr,"LUT_IPC_BEGIN output=%d\n",o+1);
                vector<int> on, off;
                for (auto &[x,y] : data.care) {
                    if (y[o] == '-') continue;
                    auto &rows = y[o] == '1' ? on : off;
                    for (char c : x) rows.push_back(1+(c=='1'));
                }
                LutCover p = {on.data(),off.data(),int(on.size()/n),int(off.size()/n),
                              nullptr,0,nullptr,0,nullptr};
                auto polarity=lut::certified_polarity(p,n);
                if (!polarity.empty()) p.polarity=polarity.data();
                fprintf(stderr,"LUT_SEED output=%d pricing=%s\n",o+1,
                        polarity.empty() ? "unrestricted" : "verified-unate");
                struct Solution {
                    LutCover &p;
                    ~Solution() { free(p.solution); free(p.columns); }
                } cleanup{p};
                LutTimes times{};
                require(lut_cover_solve(&p,n,&times), "IPC cover search failed");
                timer.account("ipc",times.ipc_wall,times.ipc_cpu);
                timer.account("polish",times.polish_wall,times.polish_cpu);
                auto literal=[&](int col,int value) {
                    require(value>=0 && value<=2 && (!value || !p.polarity ||
                            p.polarity[col]==value),"invalid IPC seed literal");
                    return "-01"[value];
                };
                for (int i=0;i<p.column_count;++i) {
                    string pattern(n,'-');
                    for (int col=0;col<n;++col)
                        pattern[col]=literal(col,p.columns[size_t(i)*n+col]);
                    charts[index].push_back(std::move(pattern));
                }
                for (int i=0;i<p.terms;++i) {
                    string x(n,'-');
                    for (int col=0;col<n;++col)
                        x[col]=literal(col,p.solution[size_t(col)*p.terms+i]);
                    auto &pins=cover[x];
                    if (pins.empty() || pins.back()!=int(index)) pins.push_back(int(index));
                }
            }
            journal.store_chart(charts[index]);
            state.seed=cover;
            state.next=int(index+1);
            journal.save();
            journal.times(o+1,0);
        }
        return cover;
    }

    // Expand only the small direct gates. A direct output has either a
    // single gate or one child gate followed by its parent. Enumerating the
    // child's OFF addresses also handles an inverted child input exactly.
    map<string,string> snapshot_rows(const lut::Cover &cover) const {
        const auto &s=journal.s;
        map<string,string> rows;
        auto attach=[&](const string &term,int o) {
            auto &bits=rows[term];
            if (bits.empty()) bits.assign(data.out.size(),'0');
            bits.at(o)='1';
        };
        for (auto &[term,cols]:cover) for (int c:cols) attach(term,s.outputs.at(c));
        map<string,int> inputs,outputs;
        for (size_t j=0;j<data.in.size();++j) inputs[data.in[j]]=int(j);
        for (size_t j=0;j<data.out.size();++j) outputs[data.out[j]]=int(j);
        map<string,const Gate*> children;
        for (auto &g:s.gates) {
            if (!outputs.count(g.output)) {children[g.output]=&g; continue;}
            int o=outputs.at(g.output);
            for (auto &cube:g.cubes) {
                string x(n,'-');
                const Gate *child=nullptr;
                char want='-';
                for (size_t j=0;j<cube.size();++j) if (cube[j]!='-') {
                    auto &name=g.inputs.at(j);
                    if (inputs.count(name)) x.at(inputs.at(name))=cube[j];
                    else { child=children.at(name); want=cube[j]; }
                }
                if (!child) {attach(x,o); continue;}
                for (unsigned v=0;v<(1u<<child->inputs.size());++v) {
                    string term=x, address;
                    bool compatible=true;
                    for (auto &name:child->inputs) {
                        char bit='0'+((v>>address.size())&1);
                        address+=bit;
                        char &slot=term.at(inputs.at(name));
                        if (slot!='-' && slot!=bit) compatible=false;
                        slot=bit;
                    }
                    if (!compatible) continue;
                    bool one=false;
                    for (auto &c:child->cubes) {
                        bool matches=true;
                        for (size_t j=0;j<c.size();++j)
                            if (c[j]!='-' && c[j]!=address[j]) matches=false;
                        if (matches) {one=true; break;}
                    }
                    if (one==(want=='1')) attach(term,o);
                }
            }
        }
        return rows;
    }
    string snapshot(const lut::Cover &cover) const {
        auto rows=snapshot_rows(cover);
        ostringstream out;
        out<<".i "<<n<<"\n.o "<<data.out.size()<<"\n.type f\n.ilb";
        for (auto &x:data.in) out<<' '<<x;
        out<<"\n.ob";
        for (auto &y:data.out) out<<' '<<y;
        out<<"\n.p "<<rows.size()<<'\n';
        for (auto &[x,y]:rows) out<<x<<' '<<y<<'\n';
        return out.str()+".e\n";
    }

    // Validate saved gates and the completed portion of the seed before
    // publishing a baseline or trusting a restored chart.
    void verify_progress() const {
        auto &s=journal.s;
        require(s.phase!=lut::Scan || size_t(s.next)<=data.out.size(),"bad scan cursor");
        for (int o:s.outputs) require(size_t(o)<data.out.size(),"bad output index");
        auto valid_term=[&](const string &t) {
            require(t.size()==data.in.size() && t.find_first_not_of("01-")==string::npos,"bad saved term");
        };
        for (auto &chart:journal.charts) for (auto &t:chart) valid_term(t);
        for (auto *cover:{&s.seed,&s.incumbent,&s.recovered})
            for (auto &row:*cover) valid_term(row.first);
        for (auto &x:s.order) valid_term(x);
        for (auto &x:s.best) valid_term(x);
        for (auto &g:gates) {
            require(g.inputs.size()<=size_t(k),"bad gate width");
            for (auto &c:g.cubes) require(c.size()==g.inputs.size() &&
                c.find_first_not_of("01-")==string::npos,"bad gate cube");
        }
        vector<bool> skip(data.out.size());
        for (int o:s.outputs) skip[o]=true;
        if (s.phase==lut::Scan) for (size_t i=s.next;i<skip.size();++i) skip[i]=true;
        validate(&skip);
    }

    void fallback(const Columns &outputs) {
        auto &charts=journal.charts;
        charts.resize(outputs.size());
        auto cover = seed(outputs,charts);
        journal.fixed_outputs.clear();
        for (const auto &[term,bits]:snapshot_rows({}))
            for (int o=0;o<int(bits.size());++o)
                if (bits[o]=='1') journal.fixed_outputs[term].push_back(o);
        cover = lut::optimize(cover,charts,data.care,outputs,k,&journal);
        lut::Network best;
        {
            lut::Timer timer("final_pack");
            best = lut::pack(cover,n,int(outputs.size()),k,journal.packing_team());
        }
        vector<string> signals = data.in;
        for (auto &g : best) {
            vector<string> pins;
            for (int p : g.pins) pins.push_back(signals.at(p));
            signals.push_back(g.output < 0 ? internal() : data.out.at(outputs.at(g.output)));
            gates.push_back({std::move(pins),signals.back(),std::move(g.cubes)});
        }
    }
    void validate(const vector<bool> *skip=nullptr) const {
        lut::Timer timer("validate_network");
        map<string,size_t> idx;
        for (auto &s : data.in) idx.emplace(s,idx.size());
        vector<vector<size_t>> pins;
        for (auto &gate : gates) {
            require(gate.inputs.size() <= size_t(k),"LUT input limit exceeded");
            pins.emplace_back();
            for (auto &s : gate.inputs) pins.back().push_back(idx.at(s));
            require(idx.emplace(gate.output,idx.size()).second,"duplicate signal");
        }
        for (auto &[x,y] : data.care) {
            string values = x;
            for (size_t i = 0; i < gates.size(); ++i) {
                char value = '0';
                for (auto &cube : gates[i].cubes) {
                    bool match = true;
                    for (size_t j = 0; j < pins[i].size(); ++j)
                        if (cube[j] != '-' && values[pins[i][j]] != cube[j]) { match=false; break; }
                    if (match) { value='1'; break; }
                }
                values += value;
            }
            for (size_t i = 0; i < y.size(); ++i)
                require((skip && skip->at(i)) || y[i] == '-' || values[idx.at(data.out[i])] == y[i],"care validation failed");
        }
    }

public:
    Synthesis(Input &d, int width, lut::Run &run) :
        data(d), n(int(d.in.size())), k(width), journal(run) {}
    string run() {
        auto &s=journal.s;
        gates=s.gates;
        serial=s.serial;
        rng=s.rng;
        Columns pending=s.outputs;
        for (auto &g:gates) data.names.insert(g.output);
        journal.snapshot=[this](const lut::Cover &c){return snapshot(c);};
        if (s.generation || s.phase!=lut::Scan) verify_progress();
        size_t start=s.phase==lut::Scan ? size_t(s.next) : data.out.size();
        for (size_t i = start; i < data.out.size(); ++i) {
            {
                lut::Timer timer("direct");
                Points rows;
                for (auto &[x,y] : data.care) if (y[i] != '-') rows.push_back({&x,y[i]-'0'});
                if (!small(rows,data.out[i])) pending.push_back(int(i));
            }
            s.gates=gates; s.rng=rng; s.serial=serial;
            s.outputs=pending; s.next=int(i+1);
            journal.save();
            journal.times(int(i+1),0);
        }
        if (s.phase==lut::Scan) {
            verify_progress();
            s.phase=lut::Seed;
            s.next=0;
            journal.save();
            journal.times(0,0);
        }
        if (!pending.empty()) fallback(pending);
        else if (s.phase!=lut::Done) {
            s.phase=lut::Scalar;
            journal.save(true);
            s.phase=lut::Done;
            journal.save();
        }
        validate();
        lut::Timer timer("emit");
        ostringstream out;
        out << ".model ccubes\n.inputs";
        for (auto &s : data.in) out << ' ' << s;
        out << "\n.outputs";
        for (auto &s : data.out) out << ' ' << s;
        out << '\n';
        for (auto &g : gates) {
            out << ".names";
            for (auto &s : g.inputs) out << ' ' << s;
            out << ' ' << g.output << '\n';
            for (auto &p : g.cubes) out << p << (p.empty() ? "1\n" : " 1\n");
        }
        out << ".end\n";
        return out.str();
    }
};
} // namespace

extern "C" int ccubes_lut_network(const char *source, const char *destination, int k,
                                  const char *resume, const char *replay) {
    try {
        require(k >= 4 && k <= 8,"expected K from 4 to 8");
        require(!filesystem::exists(destination) || !filesystem::equivalent(source,destination),
                "input and output must be distinct");
        int ranks=1;
#ifdef CCUBES_DISCOVERY_MPI
        ranks=ccubes_mpi_rwls_ranks();
#endif
        lut::Run journal(source,destination,k,lut_cover_team_size(),resume,replay,ranks);
        Input input;
        {
            lut::Timer timer("read");
            input=read_points(source);
        }
        journal.times(0,0);
        string text = Synthesis(input,k,journal).run();
        journal.times(0,journal.s.round);
        string tmp = string(destination) + ".tmp-XXXXXX";
        int fd=mkstemp(tmp.data());
        require(fd>=0,"cannot create temporary output");
        FILE *file = fdopen(fd,"wb");
        if (!file) {
            close(fd);
            remove(tmp.c_str());
            throw runtime_error("cannot open temporary output");
        }
        bool complete = fwrite(text.data(),1,text.size(),file) == text.size();
        if (fclose(file) || !complete || !ccubes_replace_file(tmp.c_str(),destination)) {
            remove(tmp.c_str());
            throw runtime_error("cannot publish BLIF output");
        }
        return 0;
    } catch (const exception &e) {
        fprintf(stderr,"LUT synthesis failed: %s\n",e.what());
        return 1;
    }
}
