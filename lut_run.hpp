/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#ifndef CCUBES_LUT_RUN_HPP
#define CCUBES_LUT_RUN_HPP
#include "lut_optimize.hpp"
#include <chrono>
#include <ctime>
#include <filesystem>
#include <functional>
#include <memory>
#include <random>

namespace lut {
struct Gate {
    std::vector<std::string> inputs;
    std::string output;
    std::vector<std::string> cubes;
};

// Each phase names the NEXT operation. Only committed values cross a save.
enum Phase { Scan, Seed, Scalar, Original, Weighted, Finish, Transfer, Edit, Between, Done };
struct Trace {
    long long groups=0,feasible=0,novel=0,projected=0,edits=0,scored=0,accepted=0;
};
struct JointProgress {
    long long best_wf=0, best_aig=0;
    int weak=0;
    // Empty active means a full pass. Preserve in-flight work on resume.
    std::string active, productive;
    Cover start;
};
struct Progress {
    JointProgress joint;
    Trace trace;
    Phase phase = Scan;
    int next = 0, round = 0, serial = 0;
    bool improved = false, limited = false;
    std::mt19937 rng{2036};
    std::vector<int> outputs;
    std::vector<Gate> gates;
    std::vector<std::string> chart_ids;
    Cover seed, recovered, incumbent;
    // A scalar position is atomic. The original exchange order stays fixed.
    int position = 0;
    std::vector<std::string> order, best;
    double elapsed = 0;
    long long ticks = 0, generation = 0;
};

std::string digest(const std::string &value);
std::string cover_id(const Cover &cover);

struct Timer {
    explicit Timer(const char *stage);
    ~Timer();
    void account(const char *stage,double wall,double seconds);
    Timer(const Timer &) = delete;
    const char *name;
    Timer *parent = nullptr;
    double started = 0, cpu = 0, child = 0, child_cpu = 0;
};
class Run {
    struct WorkerTeam;
    std::unique_ptr<WorkerTeam> pool;
    bool unavailable=false;
    bool ensure_pool();
    size_t batches=0, factor_jobs=0, aig_levels=0, packing_batches=0, packing_peak=0, peak=0;
    std::filesystem::path dir;
    std::string input, binary;
    int k, workers, ranks, lock_fd = -1;
    long long bytes = 0;
    double start, started_cpu, offset = 0, previous_save = 0, max_gap = 0;
    std::string encode() const;
    void restore(const std::filesystem::path &path, bool replay);
    void publish(const std::string &name, const std::string &data);
public:
    Progress s;
    Charts charts;
    // Original output coordinates. Rebuilt from saved direct gates on replay.
    Cover fixed_outputs;
    std::function<std::string(const Cover &)> snapshot;
    Run(const char *source, const char *destination, int k, int workers,
        const char *resume, const char *replay, int mpi_ranks=1);
    ~Run();
    Run(const Run &) = delete;
    void store_chart(const std::vector<std::string> &columns);
    void save(bool baseline=false, bool round_end=false);
    bool due() const;
    int team_size() const { return workers; }
    void times(int output, int round);
    // Coordinator only. Short, non-nested kernels share the refinement pool.
    // Their caller owns the timer and the next safe checkpoint boundary.
    PackingTeam packing_team();
    bool packing_groups(size_t count,const std::function<void(size_t,const PackingTeam &)> &score);
    void cooperate(size_t lanes, const std::function<void(size_t)> &work, bool aig=false);
    void parallel(const char *stage, size_t count, const std::function<void(size_t)> &work, bool transfer=false);
    void decision(const char *stage, int output, const std::string &choices);
};
}
#endif
