/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#ifndef CCUBES_LUT_OPTIMIZE_HPP
#define CCUBES_LUT_OPTIMIZE_HPP
#include "lut_packing.hpp"

namespace lut {
class Run;
// The IPC chart and every candidate use the same original input coordinates.
using Charts = std::vector<std::vector<std::string>>;
long long factored_literals(const Cover &cover, int outputs);
Cover optimize(const Cover &seed, const Charts &charts,
               const std::map<std::string,std::string> &care,
               const std::vector<int> &outputs, int k, Run *run=nullptr);
}
#endif
