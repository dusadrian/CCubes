/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */

/* A published checkpoint is a complete PLA, never a worker's partial state.
 * Persist the next trial number with the cover so a continuation does not
 * replay the opening search. The original care table remains authoritative. */
#include <cstdio>
#include <fstream>
#include <string>
#include "file_replace.h"

extern "C" int joint_save_checkpoint(const char *path, const JointOutput *data,
                                     int width, int outputs, int next, uint64_t bytes) {
    try {
        uint64_t peak = 0;
        Budget mem(bytes, peak);
        using Text = std::pmr::string;
        std::pmr::map<Text, Text> products(&mem);
        Text pattern(width, '-', &mem);
        for (int o = 0; o < outputs; ++o) {
            const auto &d = data[o];
            for (int t = 0; t < d.terms; ++t) {
                for (int i = 0; i < width; ++i) {
                    int v = d.solution[size_t(i)*d.terms+t];
                    if (v < 0 || v > 2) return 0;
                    pattern[i] = "-01"[v];
                }
                products.try_emplace(pattern, outputs, '0').first->second[o] = '1';
            }
        }
        std::string tmp = std::string(path) + ".tmp." +
            std::to_string(Clock::now().time_since_epoch().count());
        FILE *f = std::fopen(tmp.c_str(), "wx");
        if (!f) return 0;
        std::fprintf(f, ".i %d\n.o %d\n.p %zu\n# CCUBES_JOINT_V1 %d\n",
                     width, outputs, products.size(), next);
        for (const auto &p : products)
            std::fprintf(f, "%s %s\n", p.first.c_str(), p.second.c_str());
        std::fputs(".e\n", f);
        bool ok = !std::ferror(f);
        if (std::fclose(f) || !ok || !ccubes_replace_file(tmp.c_str(), path)) {
            std::remove(tmp.c_str());
            return 0;
        }
        return 1;
    } catch (...) { return 0; }
}

extern "C" int joint_load_checkpoint(const char *path, const JointPoints *points,
                                     JointOutput *out, int *next, uint64_t bytes,
                                     JointImprovement *cost) {
    const int w = points->width, k = points->outputs;
    try {
        std::ifstream f(path);
        std::string key, version;
        int width, outputs, count, round;
        if (!(f >> key >> width) || key != ".i" || width != w ||
            !(f >> key >> outputs) || key != ".o" || outputs != k ||
            !(f >> key >> count) || key != ".p" || count < 0 ||
            !(f >> key >> version >> round) || key != "#" || version != "CCUBES_JOINT_V1" ||
            round < 0 || round >= INT_MAX-1) return 0;

        uint64_t peak = 0;
        Budget mem(bytes, peak);
        Vec<Vec<int>> rows(&mem);
        rows.resize(k);
        std::string x, y;
        for (int i = 0; i < count; ++i) {
            if (!(f >> x >> y) || x.size() != size_t(w) || y.size() != size_t(k) ||
                x.find_first_not_of("-01") != std::string::npos ||
                y.find_first_not_of("01") != std::string::npos ||
                y.find('1') == std::string::npos) return 0;
            for (int o = 0; o < k; ++o) if (y[o] == '1') {
                if (rows[o].size() > size_t(INT_MAX-w)) return 0;
                for (char c : x) rows[o].push_back(c == '-' ? 0 : c-'0'+1);
            }
        }
        if (!(f >> key) || key != ".e" || (f >> key) || f.bad()) return 0;
        using Buffer = std::unique_ptr<int, decltype(&std::free)>;
        std::vector<Buffer> storage;
        Vec<JointOutput> trial(k, JointOutput{}, &mem);
        for (int o = 0; o < k; ++o) {
            size_t n = rows[o].size()*sizeof(int);
            if (n > mem.left) return 0;
            mem.take(n);
            Buffer p(n ? static_cast<int *>(std::malloc(n)) : nullptr, &std::free);
            if (n && !p) return 0;
            int terms = int(rows[o].size()/w);
            for (int t = 0; t < terms; ++t)
                for (int j = 0; j < w; ++j) p.get()[j*terms+t] = rows[o][t*w+j];
            trial[o].solution = p.get();
            trial[o].terms = terms;
            storage.push_back(std::move(p));
        }
        if (!points->validate(trial.data(), mem.left, *cost) || cost->initial != count) return 0;
        for (int o = 0; o < k; ++o) {
            out[o].replacement = storage[o].release();
            out[o].count = trial[o].terms;
        }
        *next = round;
        return 1;
    } catch (...) { return 0; }
}
