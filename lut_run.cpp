/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#include "lut_run.hpp"
#include "lut_worker.hpp"
#include <algorithm>
#include <atomic>
#include <exception>
#include <condition_variable>
#include <mutex>
#include <thread>
extern "C" {
#include "ccubes_threads.h"
}
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <sys/file.h>
#include <sys/resource.h>
#include <fcntl.h>
#include <unistd.h>
#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#include <mach-o/dyld.h>
#else
#include <openssl/sha.h>
#endif

namespace lut {
using namespace std;
namespace fs = filesystem;
namespace {
const char *names[] = {"scan","seed","scalar","original","weighted","finish","transfer","edit","between","done"};
constexpr int cadence = 300;
using Clock = chrono::steady_clock;
double now() { return chrono::duration<double>(Clock::now().time_since_epoch()).count(); }
double process_time() { return double(clock())/CLOCKS_PER_SEC; }
struct Totals {
    double wall=0, cpu=0;
    long long calls=0;
    int peak_workers=0;
    size_t tasks=0, full_teams=0, persistent=0, pools=0;
};
thread_local map<string,Totals> totals;
thread_local map<string,Totals> *task_totals = nullptr;
thread_local Timer *active = nullptr;
double timer_cpu() {
    if (!task_totals) return process_time();
    timespec ts{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts);
    return ts.tv_sec+ts.tv_nsec*1e-9;
}
thread_local bool enabled = false;

void check(bool ok, const string &why) {
    if (!ok) throw runtime_error("LUT checkpoint " + why);
}
string read_file(const fs::path &file) {
    ifstream f(file,ios::binary);
    check(bool(f),"cannot read " + file.string());
    ostringstream b;
    b << f.rdbuf();
    check(!f.bad(),"read failed");
    return b.str();
}
string executable() {
#ifdef __APPLE__
    uint32_t len = 0;
    _NSGetExecutablePath(nullptr,&len);
    vector<char> buf(len);
    check(!_NSGetExecutablePath(buf.data(),&len),"cannot locate executable");
    return buf.data();
#else
    return "/proc/self/exe";
#endif
}
string seal(const string &body) { return digest(body)+"\n"+body; }
string checked(const fs::path &p) {
    auto data=read_file(p);
    check(data.size()>65 && data[64]=='\n' && digest(data.substr(65))==data.substr(0,64),
          "checksum mismatch " + p.string());
    return data.substr(65);
}
string column_text(const vector<string> &v) {
    string text;
    for (auto &c:v) { text+=c; text+='\n'; }
    return text;
}
void write_cover(ostream &o,const Cover &c) {
    o<<c.size()<<'\n';
    for (auto &[term,cols]:c) {
        o<<term<<' '<<cols.size();
        for (int col:cols) o<<' '<<col;
        o<<'\n';
    }
}
void write_list(ostream &o,const vector<string> &v) {
    o<<v.size();
    for (auto &x:v) o<<' '<<quoted(x);
    o<<'\n';
}
vector<string> read_list(istream &i) {
    size_t n;
    i>>n;
    vector<string> v;
    while(n--) {string x; i>>quoted(x); v.push_back(x);}
    return v;
}
Cover read_cover(istream &i,size_t m) {
    size_t n;
    i>>n;
    Cover c;
    while(n--) {
        string term;
        size_t count;
        i>>term>>count;
        check(count && count<=m && !c.count(term),"invalid product");
        auto &cols=c[term];
        while(count--) {
            int col;
            i>>col;
            check(col>=0 && size_t(col)<m && (cols.empty() || cols.back()<col),"invalid attachment");
            cols.push_back(col);
        }
    }
    return c;
}
void flush_directory(const fs::path &p) {
    int fd=open(p.c_str(),O_RDONLY|O_DIRECTORY);
    check(fd>=0,"cannot open directory");
    int rc=fsync(fd), err=errno;
    close(fd);
    check(!rc || err==EINVAL || err==ENOTSUP,"directory flush failed");
}
}

string digest(const string &value) {
    unsigned char hash[32];
#ifdef __APPLE__
    check(value.size()<=UINT32_MAX,"object exceeds digest size limit");
    CC_SHA256(value.data(),CC_LONG(value.size()),hash);
#else
    SHA256(reinterpret_cast<const unsigned char *>(value.data()),value.size(),hash);
#endif
    static const char hex[]="0123456789abcdef";
    string text;
    for (auto b:hash) { text+=hex[b>>4]; text+=hex[b&15]; }
    return text;
}
string cover_id(const Cover &cover) {
    ostringstream o;
    write_cover(o,cover);
    return digest(o.str());
}

// Subtract nested measurements once. CPU is process-wide, including workers.
Timer::Timer(const char *stage) : name(enabled || task_totals ? stage : nullptr) {
    if (!name) return;
    (task_totals ? *task_totals : totals).try_emplace(name);
    parent=active;
    active=this;
    started=now(); cpu=timer_cpu();
}
void Timer::account(const char *stage,double wall,double seconds) {
    if (!name) return;
    auto &t=totals[stage];
    t.wall+=wall; t.cpu+=seconds; ++t.calls;
    child+=wall; child_cpu+=seconds;
}
Timer::~Timer() {
    if (!name) return;
    double w=now()-started, c=timer_cpu()-cpu;
    auto &t=(task_totals ? *task_totals : totals).at(name);
    t.wall+=w-child; t.cpu+=c-child_cpu; ++t.calls;
    if (parent) { parent->child+=w; parent->child_cpu+=c; }
    active=parent;
}

// The coordinator's timer measures elapsed time and process CPU once around
// the dispatch. Nested kernel measurements are per-worker work, not wall time.
namespace {
struct Worker {
    map<string,Totals> profile;
    size_t jobs=0;
    exception_ptr error;
};
struct Queue {
    Run &run;
    const function<void(size_t)> &work;
    size_t first, end;
    vector<Worker> slots;
    atomic<size_t> extra{0};
    atomic<bool> stop{false};
    static void consume(uint64_t, uint64_t, uint64_t, int id, int team, void *ctx) {
        auto &q=*static_cast<Queue*>(ctx);
        auto &slot=q.slots[id];
        // OpenMP may use the caller as worker zero. Detach its outer timer
        // until the barrier so child time isn't subtracted twice.
        auto *outer=active;
        active=nullptr;
        task_totals=&slot.profile;
        try {
            // Each worker owns one job. Then take the next unclaimed job.
            size_t j=q.first+id;
            while (j<q.end) {
                q.work(j);
                ++slot.jobs;
                if (q.stop.load(memory_order_relaxed) || (q.run.s.phase!=Scalar && q.run.due())) break;
                j=q.first+team+q.extra.fetch_add(1,memory_order_relaxed);
            }
        } catch (...) {
            slot.error=current_exception();
            q.stop.store(true,memory_order_relaxed);
        }
        if (worker_counts) worker_counts->jobs+=slot.jobs;
        task_totals=nullptr;
        active=outer;
    }
};
}

// One coordinator and up to workers-1 helpers live across refinement.
// Jobs complete before the coordinator changes the cover or takes a snapshot.
struct Run::WorkerTeam {
    struct alignas(64) Sample {
        WorkerCounts work;
        size_t id=0;
        double begin=0,end=0,cpu=0;
    };
    struct Lane {
        size_t calls=0;
        WorkerCounts work;
        double cpu=0,start=0,span=0,tail=0;
    };
    struct Profile {
        vector<Lane> lanes;
        size_t calls=0, active_slots=0, skipped=0, samples=0;
        double wall=0, notify=0, join=0;
    };
    mutex lock;
    condition_variable ready, complete;
    vector<thread> helpers;
    const function<void(size_t)> *job=nullptr;
    size_t capacity, generation=0, pending=0, width=0;
    bool closing=false, measure=false;
    exception_ptr failure;
    vector<Sample> samples;
    map<string,Profile> profiles;
    bool profile;

    void stop() {
        {
            lock_guard<mutex> guard(lock);
            closing=true;
        }
        ready.notify_all();
        for (auto &t:helpers) if (t.joinable()) t.join();
    }
    // A borrowed team uses the enclosing pool's workers. No extra threads.
    explicit WorkerTeam(int n,bool borrowed=false) : capacity(n),samples(n),
            profile(false) {
        if (borrowed) return;
        helpers.reserve(n-1);
        try {
            for (int i=1;i<n;++i) helpers.emplace_back([this,i]{ serve(i); });
        } catch (...) {
            stop();
            throw;
        }
    }
    ~WorkerTeam() { stop(); }
    static double thread_cpu() {
        timespec ts{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts);
        return ts.tv_sec+ts.tv_nsec*1e-9;
    }
    exception_ptr invoke(size_t id,size_t slot) {
        auto *previous=worker_counts;
        auto &sample=samples[slot];
        if (measure) {
            sample.id=id;
            sample.work={};
            worker_counts=&sample.work;
            sample.begin=now();
            sample.cpu=thread_cpu();
        }
        exception_ptr error;
        try { (*job)(slot); } catch (...) { error=current_exception(); }
        if (measure) {
            sample.cpu=thread_cpu()-sample.cpu;
            sample.end=now();
            worker_counts=previous;
        }
        return error;
    }
    void serve(size_t id) {
        size_t seen=0;
        unique_lock<mutex> guard(lock);
        for (;;) {
            double waiting=worker_counts ? now() : 0;
            ready.wait(guard,[&]{return closing || generation!=seen;});
            if (worker_counts) worker_counts->wait+=now()-waiting;
            if (closing) return;
            seen=generation;
            if (id>=width) continue;
            size_t slot=id;
            guard.unlock();
            auto error=invoke(id,slot);
            guard.lock();
            if (error && !failure) failure=error;
            if (!--pending) complete.notify_one();
        }
    }
    void submit(size_t count,const function<void(size_t)> &work,const char *stage) {
        if (count<2 || count>capacity) throw logic_error("invalid pool width");
        Profile *p=profile ? &profiles[stage] : nullptr;
        if (p && p->lanes.empty()) p->lanes.resize(capacity);
        unique_lock<mutex> guard(lock);
        job=&work;
        width=count; pending=count-1;
        failure=nullptr;
        ++generation;
        // Clock reads are expensive relative to individual probes. Sample
        // every 64th recipient dispatch. Count widths on every dispatch.
        measure=p && (strcmp(stage,"transfer_candidates") || p->calls%64==0);
        double start=measure ? now() : 0;
        guard.unlock();
        ready.notify_all();
        double issued=measure ? now() : 0;
        auto error=invoke(0,0);
        double joining=(measure || worker_counts) ? now() : 0;
        guard.lock();
        complete.wait(guard,[&]{return !pending;});
        job=nullptr;
        if (worker_counts) worker_counts->wait+=now()-joining;
        if (p) {
            ++p->calls;
            p->active_slots+=count;
            p->skipped+=capacity-count;
            if (measure) {
                double end=now();
                ++p->samples;
                p->wall+=end-start;
                p->notify+=issued-start;
                p->join+=end-joining;
                for (size_t i=0;i<count;++i) {
                    auto &x=samples[i];
                    auto &t=p->lanes[x.id];
                    ++t.calls;
                    t.cpu+=x.cpu;
                    t.start+=x.begin-start;
                    t.span+=x.end-x.begin;
                    t.tail+=end-x.end;
                    t.work.jobs+=x.work.jobs;
                    t.work.claims+=x.work.claims;
                    t.work.reductions+=x.work.reductions;
                    t.work.wait+=x.work.wait;
                }
            }
        }
        if (error) rethrow_exception(error);
        if (failure) rethrow_exception(failure);
    }
    void report() const {
        for (const auto &[stage,p]:profiles) {
            fprintf(stderr,"LUT_DISPATCH stage=%s calls=%zu slots=%zu skipped=%zu samples=%zu wall=%.9f notify=%.9f join=%.9f\n",
                stage.c_str(),p.calls,p.active_slots,p.skipped,p.samples,p.wall,p.notify,p.join);
            for (size_t id=0;id<p.lanes.size();++id) {
                auto &t=p.lanes[id];
                fprintf(stderr,"LUT_WORKER stage=%s id=%zu samples=%zu cpu=%.9f start=%.9f span=%.9f tail=%.9f wait=%.9f jobs=%zu claims=%zu reductions=%zu\n",
                        stage.c_str(),id,t.calls,t.cpu,t.start,t.span,t.tail,t.work.wait,
                        t.work.jobs,t.work.claims,t.work.reductions);
            }
        }
    }
};

bool Run::ensure_pool() {
    if (unavailable || workers<2 || ccubes_effective_thread_count(workers)!=workers)
        return false;
    if (!pool) {
        try { pool=make_unique<WorkerTeam>(workers); }
        catch (const system_error &) { unavailable=true; return false; }
    }
    return true;
}

PackingTeam Run::packing_team() {
    if (!ensure_pool()) return {};
    return {size_t(workers),[this](size_t width,const function<void(size_t)> &fn) {
        if (width<2 || width>size_t(workers)) throw logic_error("invalid packing width");
        ++packing_batches;
        packing_peak=max(packing_peak,width);
        pool->submit(width,fn,"packing");
    }};
}

// Split idle capacity between tied covers for this one output. Leaders
// own independent price sequences and only dispatch to their borrowed lanes.
bool Run::packing_groups(size_t count,const function<void(size_t,const PackingTeam &)> &score) {
    if (count<2 || count>size_t(workers)/2 || !ensure_pool()) return false;
    if (s.phase!=Scalar && due()) save();
    Timer timer("pack_ties");
    vector<unique_ptr<WorkerTeam>> groups;
    for (size_t j=0;j<count;++j)
        groups.emplace_back(make_unique<WorkerTeam>(workers/count+(j<size_t(workers)%count),true));
    pool->submit(workers,[&](size_t id) {
        auto &team=*groups[id%count];
        if (id>=count) {team.serve(id/count);return;}
        try {
            score(id,{team.capacity,[&team](size_t width,const function<void(size_t)> &fn) {
                team.submit(width,fn,"packing");
            }});
        } catch (...) {team.stop();throw;}
        team.stop();
    },"pack_ties");
    fprintf(stderr,"LUT_TEAM round=%d output=%d stage=pack_ties requested=%d workers=%d tasks=%zu groups=%zu smallest=%zu largest=%zu\n",
            s.round,s.outputs.at(s.next)+1,workers,workers,count,count,groups.back()->capacity,groups.front()->capacity);
    return true;
}

void Run::cooperate(size_t lanes,const function<void(size_t)> &work,bool aig) {
    if (!lanes || lanes>size_t(workers)) throw logic_error("invalid refinement width");
    if (lanes==1 || !ensure_pool()) {
        for (size_t id=0;id<lanes;++id) work(id);
        return;
    }
    ++(aig ? aig_levels : factor_jobs);
    peak=max(peak,lanes);
    pool->submit(lanes,work,aig ? "aig" : "factor");
}

void Run::parallel(const char *stage,size_t count,const function<void(size_t)> &work,bool transfer) {
    const bool batch=transfer && std::strcmp(stage,"transfer_candidates")==0;
    const bool start_pool=!pool;
    if (batch && count>1 && count<=size_t(workers) && ensure_pool()) {
        if (s.phase!=Scalar && due()) save();
        Timer timer(stage);
        pool->submit(count,work,stage);
        auto &t=totals.at(stage);
        t.peak_workers=max(t.peak_workers,int(count));
        t.tasks+=count;
        t.pools+=start_pool;
        ++t.persistent;
        t.full_teams+=count==size_t(workers);
        return;
    }
    size_t first=0;
    while (first<count) {
        // Scalar saves are handled between windows, when both the best
        // cover and the next position reflect the last ordered commit.
        if (s.phase!=Scalar && due()) save();
        Timer timer(stage);
        int team=int(min<size_t>(workers,count-first));
        Queue q{*this,work,first,count,vector<Worker>(team)};
        int used=0;
        if (team>1 && ensure_pool()) {
            used=team;
            ++batches;
            peak=max(peak,size_t(team));
            pool->submit(team,[&](size_t id){Queue::consume(0,0,0,int(id),team,&q);},stage);
        } else if (!ccubes_parallel_for_counted(0,count-first,team,true,Queue::consume,&q,&used))
            throw runtime_error("cannot dispatch LUT workers");
        map<string,Totals> kernels;
        size_t jobs=0;
        for (auto &slot:q.slots) {
            if (slot.error) rethrow_exception(slot.error);
            jobs+=slot.jobs;
            for (auto &[name,v]:slot.profile) {
                auto &t=kernels[name];
                t.wall+=v.wall; t.cpu+=v.cpu; t.calls+=v.calls;
            }
        }
        if (!jobs || jobs>count-first) throw logic_error("invalid LUT queue progress");
        int out=transfer ? 0 : s.outputs.at(s.next)+1;
        // Hundreds of thousands of short recipient batches per design.
        // Aggregate their team counts at the existing timing boundary.
        if (batch) {
            auto &t=totals.at(stage);
            t.peak_workers=max(t.peak_workers,used);
            t.tasks+=jobs;
            t.full_teams+=used==workers;
        } else fprintf(stderr,"%s round=%d output=%d stage=%s requested=%d workers=%d tasks=%zu\n",
                transfer ? "LUT_TRANSFER_TEAM" : "LUT_TEAM",s.round,out,stage,workers,used,jobs);
        for (auto &[name,t]:kernels)
            fprintf(stderr,"LUT_WORK round=%d output=%d stage=%s kernel=%s calls=%lld worker_seconds=%.9f cpu=%.9f\n",
                    s.round,out,stage,name.c_str(),t.calls,t.wall,t.cpu);
        // Only an elapsed checkpoint request can split a queue. All claimed
        // indices have finished and they form a contiguous prefix.
        first+=jobs;
    }
}

void Run::times(int output,int round) {
    check(!active,"timer still active at reporting boundary");
    for (auto &[name,t]:totals) {
        if (t.peak_workers)
            fprintf(stderr,"LUT_TRANSFER_BATCHES round=%d stage=%s requested=%d peak_workers=%d full_teams=%zu batches=%lld tasks=%zu persistent=%zu pools=%zu\n",
                    round,name.c_str(),workers,t.peak_workers,t.full_teams,t.calls,t.tasks,t.persistent,t.pools);
        fprintf(stderr,"LUT_TIME output=%d round=%d stage=%s calls=%lld wall=%.9f cpu=%.9f\n",
                output,round,name.c_str(),t.calls,t.wall,t.cpu);
    }
    totals.clear();
}
void Run::decision(const char *stage,int output,const string &choices) {
    Timer timer("trace");
    fprintf(stderr,"LUT_DECISION stage=%s round=%d output=%d proposals=%s incumbent=%s\n",
            stage,s.round,output,choices.c_str(),cover_id(s.incumbent).c_str());
}

void Run::publish(const string &name,const string &data) {
    auto path=dir/name;
    string temp=path.string()+".tmp-XXXXXX";
    int fd=mkstemp(temp.data());
    check(fd>=0,"cannot create temporary file");
    size_t pos=0;
    while(pos<data.size()) {
        ssize_t n=write(fd,data.data()+pos,min<size_t>(data.size()-pos,1<<20));
        if (n<0 && errno==EINTR) continue;
        if (n<=0) break;
        pos+=size_t(n);
    }
    bool ok=pos==data.size() && !fsync(fd);
    if (close(fd) || !ok || rename(temp.c_str(),path.c_str())) {
        unlink(temp.c_str());
        throw runtime_error("LUT checkpoint publication failed for "+name);
    }
    flush_directory(dir);
    bytes+=data.size();
}

string Run::encode() const {
    ostringstream o;
    o<<"LUT4 "<<input<<' '<<k<<' '<<binary<<' '<<workers<<' '<<ranks<<'\n'
     <<s.generation<<' '<<setprecision(17)<<s.elapsed<<' '<<s.ticks<<' '
     <<int(s.phase)<<' '<<s.next<<' '<<s.round<<' '<<s.improved<<' '<<s.limited<<' '
     <<s.position<<' '<<s.serial<<'\n'<<s.rng<<'\n';
    auto &t=s.trace;
    o<<t.groups<<' '<<t.feasible<<' '<<t.novel<<' '<<t.projected<<' '<<t.edits<<' '<<t.scored<<' '<<t.accepted<<'\n';
    o<<s.outputs.size();
    for (int j:s.outputs) o<<' '<<j;
    o<<'\n'<<s.gates.size()<<'\n';
    for (auto &g:s.gates) {
        o<<quoted(g.output)<<'\n';
        write_list(o,g.inputs); write_list(o,g.cubes);
    }
    write_list(o,s.chart_ids);
    write_cover(o,s.seed); write_cover(o,s.recovered); write_cover(o,s.incumbent);
    write_list(o,s.order); write_list(o,s.best);
    auto &j=s.joint;
    o<<j.best_wf<<' '<<j.best_aig<<' '<<j.weak<<' '
     <<quoted(j.active)<<' '<<quoted(j.productive)<<'\n';
    write_cover(o,j.start);
    return seal(o.str());
}
void Run::restore(const fs::path &path,bool replay) {
    Progress x;
    istringstream i(checked(path));
    i.exceptions(ios::failbit|ios::badbit);
    string magic,src,build;
    int size,team,phase;
    i>>magic>>src>>size>>build>>team;
    check((magic=="LUT4" || (replay && (magic=="LUT3" || magic=="LUT2" || magic=="LUT1"))) && src==input && size==k,"schema, input or K mismatch");
    check(replay || (build==binary && team==workers),"binary or worker count mismatch");
    // Older post-IPC baselines omit the rank count and study options.
    string layout;
    getline(i,layout);
    if (!replay) {
        int saved_ranks;
        istringstream fields(layout);
        check(bool(fields>>saved_ranks) && saved_ranks==ranks,"MPI rank count mismatch");
    }
    i>>x.generation>>x.elapsed>>x.ticks>>phase>>x.next>>x.round>>x.improved>>x.limited
     >>x.position>>x.serial;
    string rng_line;
    getline(i,rng_line);
    getline(i,rng_line);
    // Only the unfinished direct scan still uses the C++ engine. Its
    // stream representation can differ between standard libraries.
    if (phase==Scan) {
        istringstream rng(rng_line);
        check(bool(rng>>x.rng),"invalid random state");
    }
    check(phase>=Scan && phase<=Done && x.next>=0 && x.position>=0 && x.round>=0,"invalid cursor");
    x.phase=Phase(phase);
    check(!replay || (x.phase==Scalar && !x.next && !x.position),"expected post-IPC fixture");
    size_t m,n;
    auto &t=x.trace;
    i>>t.groups>>t.feasible>>t.novel>>t.projected>>t.edits>>t.scored>>t.accepted;
    i>>m;
    for (size_t j=0;j<m;++j) {
        int v; i>>v;
        check(v>=0 && (!j || v>x.outputs.back()),"invalid output order");
        x.outputs.push_back(v);
    }
    i>>n;
    while(n--) {
        Gate g; i>>quoted(g.output);
        g.inputs=read_list(i); g.cubes=read_list(i);
        x.gates.push_back(std::move(g));
    }
    x.chart_ids=read_list(i);
    x.seed=read_cover(i,m); x.recovered=read_cover(i,m); x.incumbent=read_cover(i,m);
    x.order=read_list(i); x.best=read_list(i);
    if (magic!="LUT1") {
        auto &j=x.joint;
        i>>j.best_wf>>j.best_aig>>j.weak>>quoted(j.active)>>quoted(j.productive);
        j.start=read_cover(i,m);
        if (magic=="LUT3") {
            int misses;
            bool changed;
            i>>misses>>changed; // Older post-IPC baselines have no transfer history.
            check(misses==0 && !changed,"invalid baseline transfer history");
        }
        auto mask=[&](const string &v) { return v.size()==m && v.find_first_not_of("01")==string::npos; };
        bool working=phase==Transfer || phase==Edit;
        check(j.best_wf>=0 && j.best_aig>=0 && j.weak>=0 && j.weak<=3 &&
              (j.active.empty() || (mask(j.active) && j.weak==1)) &&
              (working ? mask(j.productive) : j.productive.empty() && j.start.empty()),
              "invalid joint stopping state");
    }
    check((phase==Scan || size_t(x.next)<=m) && size_t(x.position)<=x.order.size() &&
          x.chart_ids.size()==(phase==Scan ? 0 : phase==Seed ? size_t(x.next) : m),"inconsistent progress");
    Charts loaded;
    for (auto &id:x.chart_ids) {
        check(id.size()==64 && id.find_first_not_of("0123456789abcdef")==string::npos,"invalid chart key");
        string text=read_file(path.parent_path()/(id+".chart"));
        check(digest(text)==id,"chart checksum mismatch");
        loaded.emplace_back();
        istringstream lines(text);
        for (string t;getline(lines,t);) loaded.back().push_back(t);
        if (replay) publish(id+".chart",text);
    }
    s=std::move(x);
    charts=std::move(loaded);
    if (replay) { s.generation=s.ticks=0; s.elapsed=0; }
    offset=previous_save=s.elapsed;
    fprintf(stderr,"LUT_RESTORE mode=%s phase=%s next=%d round=%d generation=%lld source_build=%s\n",
            replay?"replay":"resume",names[s.phase],s.next,s.round,s.generation,build.c_str());
}

Run::Run(const char *source,const char *destination,int width,int team,
         const char *resume,const char *replay,int mpi_ranks) : k(width), workers(team),ranks(mpi_ranks),start(now()),started_cpu(process_time()) {
    input=digest(read_file(source));
    binary=digest(read_file(executable()));
    if (resume) {
        dir=resume;
        check(fs::is_directory(dir),"directory missing");
    } else {
        string base=string(destination)+".lut-state";
        dir=base;
        for (int suffix=1;!fs::create_directory(dir);++suffix)
            dir=base+"-"+to_string(suffix);
        fs::permissions(dir,fs::perms::owner_all);
        flush_directory(fs::absolute(dir).parent_path());
    }
    auto parent=fs::weakly_canonical(fs::absolute(destination).parent_path());
    check(!replay || parent!=fs::canonical(replay),"cannot overwrite replay source");
    check(parent!=fs::canonical(dir),
          "destination must be outside state directory");
    // Lock the directory itself so a stale lock file cannot block recovery.
    lock_fd=open(dir.c_str(),O_RDONLY|O_DIRECTORY);
    try {
        check(lock_fd>=0 && !flock(lock_fd,LOCK_EX|LOCK_NB),"directory locked");
        fprintf(stderr,"LUT_RUN dir=%s input=%s binary=%s workers=%d K=%d compiler=\"%s\"\n",
                dir.c_str(),input.c_str(),binary.c_str(),workers,k,__VERSION__);
        fprintf(stderr,"LUT_LAYOUT ranks=%d threads=%d concurrent_outputs=1\n",
                ranks, workers);
        if (resume) {
            // Only consider complete, checksum-verified generations. A failed
            // write always targets the slot opposite the last good one.
            vector<pair<long long,fs::path>> slots;
            for (auto name:{"state.0","state.1"}) if (fs::exists(dir/name)) {
                try {
                    istringstream f(checked(dir/name));
                    string line;
                    getline(f,line);
                    long long seq;
                    check(bool(f>>seq) && seq>0,"invalid sequence");
                    slots.emplace_back(seq,dir/name);
                } catch (const exception &e) { fprintf(stderr,"LUT_FALLBACK %s\n",e.what()); }
            }
            sort(slots.rbegin(),slots.rend());
            check(!slots.empty(),"no valid generations");
            for (auto &slot:slots) {
                try { restore(slot.second,false); break; }
                catch (const exception &e) {
                    if (&slot==&slots.back()) throw;
                    fprintf(stderr,"LUT_FALLBACK %s\n",e.what());
                }
            }
        } else if (replay) restore(fs::path(replay)/"baseline",true);
        enabled=true;
    } catch (...) {
        if (lock_fd>=0) close(lock_fd);
        throw;
    }
}
Run::~Run() {
    if (pool) {
        pool->report();
        pool.reset();
        fprintf(stderr,"LUT_POOL workers=%d peak=%zu batches=%zu factor_jobs=%zu aig_levels=%zu packing_batches=%zu packing_peak=%zu\n",
                workers,peak,batches,factor_jobs,aig_levels,packing_batches,packing_peak);
    }
    enabled=false;
    totals.clear();
    close(lock_fd);
    struct rusage r{};
    getrusage(RUSAGE_SELF,&r);
    fprintf(stderr,"LUT_SESSION wall=%.9f cpu=%.9f max_save_gap=%.6f checkpoint_bytes=%lld maxrss_kib=%lld limited=%d\n",
            now()-start,process_time()-started_cpu,max_gap,bytes,(long long)r.ru_maxrss
#ifdef __APPLE__
            /1024
#endif
            ,int(s.limited));
}
void Run::store_chart(const vector<string> &columns) {
    Timer t("checkpoint");
    string data=column_text(columns),id=digest(data);
    string file=id+".chart";
    if (!fs::exists(dir/file) || digest(read_file(dir/file))!=id) publish(file,data);
    s.chart_ids.push_back(id);
}
bool Run::due() const {
    return offset+(now()-start)>=(s.ticks+1)*cadence;
}
void Run::save(bool baseline,bool round_end) {
    Timer t("checkpoint");
    double began=now();
    s.elapsed=offset+(began-start);
    auto previous=s.ticks;
    s.ticks=static_cast<long long>(s.elapsed/cadence);
    ++s.generation;
    string state=encode();
    bool fifth=round_end && s.round>0 && s.round%5==0;
    bool complete=s.phase>=Scalar;
    string pla;
    if (complete && (baseline || s.phase==Done || round_end || previous<s.ticks))
        pla=snapshot(s.incumbent);
    auto archive=[&](const string &name) {
        if (complete) publish(name+".pla",pla);
        publish(name,state);
    };
    if (baseline) {
        archive("baseline");
        fprintf(stderr,"LUT_BASELINE seed=%s charts=%s outputs=%zu\n",
                cover_id(s.seed).c_str(),digest(column_text(s.chart_ids)).c_str(),s.outputs.size());
    }
    for (auto j=previous+1;j<=s.ticks;++j) {
        archive("seconds-"+to_string(j*cadence));
        fprintf(stderr,"LUT_INTERVAL requested=%lld saved=%.6f phase=%s complete=%d\n",
                j*cadence,offset+now()-start,names[s.phase],int(complete));
    }
    if (round_end) {
        auto name="round-"+to_string(s.round)+".pla";
        publish(name,pla);
        publish(name+".sha256",digest(pla)+"\n");
    }
    if (fifth) publish("round-"+to_string(s.round),state);
    if (s.phase==Done) {
        archive("final");
        // Bind optional external mapping to this input and the terminal
        // checkpoint. Round zero is the pre-refinement control.
        publish("finalists",seal(input+" "+digest(state)+" "+digest(pla)+" "+
                                 to_string(s.round)+"\n"));
    }
    auto slot="state."+to_string(s.generation%2);
    publish(slot,state);
    check(read_file(dir/slot)==state,"read-back failure");
    double durable=offset+now()-start;
    max_gap=max(max_gap,durable-previous_save);
    previous_save=durable;
    fprintf(stderr,"LUT_SAVE generation=%lld phase=%s next=%d position=%d round=%d complete=%d "
            "elapsed=%.6f durable=%.6f ticks=%lld fifth=%d\n",s.generation,names[s.phase],
            s.next,s.position,s.round,int(complete),s.elapsed,durable,s.ticks,int(fifth));
}
}
