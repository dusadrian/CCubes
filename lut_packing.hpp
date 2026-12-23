/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#ifndef CCUBES_LUT_PACKING_HPP
#define CCUBES_LUT_PACKING_HPP

#include <map>
#include <memory>
#include <functional>
#include <string>
#include <vector>

namespace lut {
using Cover = std::map<std::string, std::vector<int>>;
struct Node {
    // Primary inputs first, then internal nodes in topological order.
    std::vector<int> pins;
    int output;  // local output index or -1
    std::vector<std::string> cubes;
};
using Network = std::vector<Node>;
// Coordinator-owned synchronous pool. Nested candidate scorers use the
// default serial team so they never recursively submit to their own pool.
struct PackingTeam {
    std::size_t workers=1;
    std::function<void(std::size_t,const std::function<void(std::size_t)> &)> launch;
};
Network pack(const Cover &cover, int width, int outputs, int k,const PackingTeam &team={});
// A frozen reference may serve simultaneous tie candidates. Each candidate
// recomputes its own global factor prices, gate sharing and output wiring.
class PackingReference {
    struct Data;
    std::shared_ptr<Data> data;
public:
    PackingReference(const Cover &,int width,int outputs,int k,const PackingTeam &team={});
    std::size_t baseline() const;
    std::size_t size(const Cover &,std::size_t *reused=nullptr,const PackingTeam &team={}) const;
};
struct TransferInfo {
    const char *status = "ok";
    size_t hits=0, solves=0, rechecks=0;
    size_t screened=0, rejected=0, evaluated=0, consumed=0;
    size_t windows=0, reduced=0, widest=0, narrowest=0;
    bool repeated=false;
    double index_wall = 0, index_cpu = 0;
};
using TransferDispatch = std::function<void(const char *,size_t,const std::function<void(size_t)> &)>;
// One immutable care table, output order and K per optimization.
class TransferSession {
    struct Data;
    std::shared_ptr<Data> data;
public:
    TransferSession(const std::map<std::string,std::string> &care,
                    const std::vector<int> &outputs,int k,int workers,TransferDispatch dispatch);
    Cover apply(const Cover &cover,bool literals,TransferInfo &info);
};
Cover redistribute(const Cover &cover, const std::map<std::string, std::string> &care,
                   const std::vector<int> &outputs, int k, bool literals_only=false,
                   TransferInfo *info=nullptr);
}
#endif
