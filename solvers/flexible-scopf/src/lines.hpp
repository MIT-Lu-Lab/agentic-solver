/*
Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// Which branches are in service. A branch buys power at one end and sells it at the other; at the prices of a solution it
// earns or loses money, and one that loses money is a candidate to open, one that would earn is a candidate to close.
#pragma once
#include "solve.hpp"

namespace flex {
// dollars per hour that branch j earns at the voltages and prices of x, its overload included; u: its ratio or phase
inline double line_earn(const Net& N, int j, const State& x, int c) {
  const Branch& b = N.br[j];
  double f[4];
  branch_flow(b, b.type ? x.u[j] : 0, x.v[b.f], x.v[b.t], x.th[b.f], x.th[b.t], f);
  const double R = b.R[c], o = std::max(std::hypot(f[0], f[1]) - R * (b.line ? x.v[b.f] : 1),
                                        std::hypot(f[2], f[3]) - R * (b.line ? x.v[b.t] : 1));
  return -(x.lp[b.f] * f[0] + x.lq[b.f] * f[1] + x.lp[b.t] * f[2] + x.lq[b.t] * f[3]) - (o > 0 ? cost_up(N.sc, o, R) : 0);
}
struct Union {  // sets of buses that are connected
  vector<int> up;
  explicit Union(size_t n) : up(n) { std::iota(up.begin(), up.end(), 0); }
  int root(int a) {
    while (up[a] != a) a = up[a] = up[up[a]];
    return a;
  }
  bool join(int a, int b) {
    a = root(a);
    b = root(b);
    if (a == b) return false;
    up[a] = b;
    return true;
  }
};
// Closes again what cuts the grid into parts: of the branches in open (the most valuable to open first) as few as needed
inline void keep_connected(const Net& N, vector<char>& sw, const vector<int>& open, int out = -1) {
  Union U(N.bus.size());
  for (size_t j = 0; j < N.br.size(); ++j)
    if (sw[j] && (int)j != out) U.join(N.br[j].f, N.br[j].t);
  for (size_t k = open.size(); k-- > 0;)
    if (!sw[open[k]] && open[k] != out && U.join(N.br[open[k]].f, N.br[open[k]].t)) sw[open[k]] = 1;
}
}  // namespace flex
