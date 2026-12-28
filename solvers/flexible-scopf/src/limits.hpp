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

// Ranges of one state of the grid: the base case, or an outage given the base case.
#pragma once
#include "ipm.hpp"

namespace flex {
inline void load_range(const Load& l, int c, double t_before, double& lo, double& hi) {
  lo = l.tmin;
  hi = l.tmax;
  if (std::fabs(l.p0) > 1e-9) {
    double a = t_before - l.rd[c] / l.p0, b = t_before + l.ru[c] / l.p0;
    if (l.p0 < 0) {
      a = t_before + l.ru[c] / l.p0;
      b = t_before - l.rd[c] / l.p0;
    }
    lo = std::max(lo, a);
    hi = std::min(hi, b);
    if (lo > hi) lo = hi = std::min(std::max(0.5 * (lo + hi), l.tmin), l.tmax);
  }
}
// was: on before; returns false if the unit cannot be in this state
inline bool gen_range(const Gen& g, int c, bool was, double before, double& lo, double& hi) {
  lo = g.pl;
  hi = g.ph;
  if (was) {
    lo = std::max(lo, before - g.rd[c]);
    hi = std::min(hi, before + g.ru[c]);
  } else
    hi = std::min(hi, g.pl + g.ru[c]);
  if (lo > hi + 1e-6) return false;
  hi = std::max(hi, lo);
  return true;
}
// Everything free that may move without starting or stopping anything. k: outage or -1; base: null for the base case
inline Spec free_spec(const Net& N, int k, const Sol* base) {
  Spec s;
  const int c = base != nullptr;
  s.c = c;
  s.sw.resize(N.br.size());
  s.ulo.resize(N.br.size());
  s.uhi.resize(N.br.size());
  for (size_t j = 0; j < N.br.size(); ++j) {
    const Branch& b = N.br[j];
    s.sw[j] = c ? base->sw[j] : b.on0;
    if (k >= 0 && (int)j == N.ctg[k].br) s.sw[j] = 0;
    s.ulo[j] = std::min(b.at(-b.nst), b.at(b.nst));
    s.uhi[j] = std::max(b.at(-b.nst), b.at(b.nst));
    if (!b.type) s.ulo[j] = s.uhi[j] = 0;
  }
  s.blo.assign(N.bus.size(), 0.0);
  s.bhi = s.blo;
  for (auto& h : N.sh) {
    s.blo[h.bus] += h.lo;
    s.bhi[h.bus] += h.hi;
  }
  s.on.resize(N.gen.size());
  s.plo.assign(N.gen.size(), 0.0);
  s.phi = s.plo;
  for (size_t j = 0; j < N.gen.size(); ++j) {
    const bool was = c ? base->on[j] : N.gen[j].on0;
    s.on[j] = was && !(k >= 0 && (int)j == N.ctg[k].gen);
    if (s.on[j]) gen_range(N.gen[j], c, true, c ? base->p[j] : N.gen[j].p0, s.plo[j], s.phi[j]);
  }
  s.tlo.resize(N.load.size());
  s.thi.resize(N.load.size());
  for (size_t j = 0; j < N.load.size(); ++j) load_range(N.load[j], c, c ? base->t[j] : 1, s.tlo[j], s.thi[j]);
  return s;
}
inline State state_of(const Net& N, const Sol& x) {
  State s;
  s.v = x.v;
  s.th = x.th;
  s.p = x.p;
  s.q = x.q;
  s.t = x.t;
  s.b.assign(N.bus.size(), 0.0);
  for (size_t h = 0; h < N.sh.size(); ++h) s.b[N.sh[h].bus] += N.sh[h].comb[x.sh[h]].first;
  s.u.assign(N.br.size(), 0.0);
  for (size_t j = 0; j < N.br.size(); ++j) s.u[j] = N.br[j].at(x.st[j]);
  return s;
}
}  // namespace flex
