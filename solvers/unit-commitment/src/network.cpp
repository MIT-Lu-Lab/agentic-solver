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

#include "network.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <set>
#include <stdexcept>
#include <type_traits>

namespace uc {
namespace {

// Sparse LDL' factorization of a symmetric positive definite matrix, with a minimum degree order.
class Cholesky {
 public:
  // adj[i]: (j, value) of the off-diagonal entries, both triangles.
  Cholesky(const std::vector<std::vector<std::pair<int, double>>>& adj, std::vector<double> diag) : n_(int(diag.size())), d_(n_) {
    std::vector<std::vector<int>> nb(n_);
    for (int i = 0; i < n_; ++i) for (auto& [j, v] : adj[i]) if (v != 0) nb[i].push_back(j);
    for (auto& v : nb) std::sort(v.begin(), v.end()), v.erase(std::unique(v.begin(), v.end()), v.end());
    std::set<std::pair<int, int>> queue;
    for (int i = 0; i < n_; ++i) queue.insert({int(nb[i].size()), i});
    pos_.assign(n_, -1), perm_.reserve(n_);
    std::vector<int> merged;
    std::vector<std::vector<int>> pattern(n_);
    while (!queue.empty()) {
      const int k = queue.begin()->second;
      queue.erase(queue.begin());
      pos_[k] = int(perm_.size()), perm_.push_back(k);
      const std::vector<int> c = std::move(nb[k]);
      for (int i : c) {
        queue.erase({int(nb[i].size()), i});
        merged.clear();
        std::set_union(nb[i].begin(), nb[i].end(), c.begin(), c.end(), std::back_inserter(merged));
        merged.erase(std::remove_if(merged.begin(), merged.end(), [&](int j) { return j == i || j == k; }), merged.end());
        nb[i] = merged;
        queue.insert({int(nb[i].size()), i});
      }
      pattern[k] = c;
    }
    // Columns of L in elimination order, filled right-looking.
    ptr_.assign(n_ + 1, 0);
    for (int c = 0; c < n_; ++c) ptr_[c + 1] = ptr_[c] + pattern[perm_[c]].size();
    idx_.resize(ptr_[n_]), val_.assign(ptr_[n_], 0);
    for (int c = 0; c < n_; ++c) {
      size_t w = ptr_[c];
      for (int j : pattern[perm_[c]]) idx_[w++] = pos_[j];
      std::sort(idx_.begin() + long(ptr_[c]), idx_.begin() + long(ptr_[c + 1]));
    }
    std::vector<double> dense(n_, 0);
    std::vector<int> slot(n_);
    for (int i = 0; i < n_; ++i) d_[pos_[i]] = diag[i];
    for (int i = 0; i < n_; ++i)
      for (auto& [j, v] : adj[i]) if (pos_[i] < pos_[j]) val_[find(pos_[i], pos_[j])] += v;
    for (int c = 0; c < n_; ++c) {
      const double dc = d_[c];
      if (!(std::fabs(dc) > 1e-12)) throw std::runtime_error("the transmission network is not connected");
      for (size_t a = ptr_[c]; a < ptr_[c + 1]; ++a) {
        const int i = idx_[a];
        const double f = val_[a] / dc;
        d_[i] -= f * val_[a];
        size_t w = ptr_[i];
        for (size_t b = a + 1; b < ptr_[c + 1]; ++b) {
          while (idx_[w] < idx_[b]) ++w;
          val_[w] -= f * val_[b];
        }
      }
      for (size_t a = ptr_[c]; a < ptr_[c + 1]; ++a) val_[a] /= dc;
    }
  }
  // Solves for the right-hand side e_i - e_j (either index may be -1). z in original order.
  void solve(int i, int j, std::vector<double>& z, std::vector<double>& work) const {
    work.assign(n_, 0);
    int first = n_;
    if (i >= 0) work[pos_[i]] += 1, first = std::min(first, pos_[i]);
    if (j >= 0) work[pos_[j]] -= 1, first = std::min(first, pos_[j]);
    for (int c = first; c < n_; ++c) {
      const double v = work[c];
      if (v == 0) continue;
      for (size_t a = ptr_[c]; a < ptr_[c + 1]; ++a) work[idx_[a]] -= val_[a] * v;
    }
    for (int c = n_ - 1; c >= 0; --c) {
      double v = work[c] / d_[c];
      for (size_t a = ptr_[c]; a < ptr_[c + 1]; ++a) v -= val_[a] * work[idx_[a]];
      work[c] = v;
    }
    z.resize(n_);
    for (int c = 0; c < n_; ++c) z[perm_[c]] = work[c];
  }

 private:
  int n_;
  std::vector<double> d_, val_;
  std::vector<int> pos_, perm_, idx_;
  std::vector<size_t> ptr_;
  size_t find(int c, int i) const { return size_t(std::lower_bound(idx_.begin() + long(ptr_[c]), idx_.begin() + long(ptr_[c + 1]), i) - idx_.begin()); }
};

// The values of a few periods.
constexpr int kPeriods = 8;
typedef double Block __attribute__((vector_size(kPeriods * sizeof(double))));
inline Block load(const double* p) {
  Block b;
  std::memcpy(&b, p, sizeof b);
  return b;
}

}  // namespace

Network::Network(const Instance& I_, Crew* crew) : I(I_), L_(int(I_.lines.size())), B_(I_.nbus), T_(I_.T) {
  auto limited = [&](const Line& a) {
    return a.from != a.to && (*std::min_element(a.normal.begin(), a.normal.end()) < 1e7 || *std::min_element(a.emergency.begin(), a.emergency.end()) < 1e7);
  };
  if (B_ < 2 || std::none_of(I.lines.begin(), I.lines.end(), limited)) L_ = 0;
  if (L_ == 0) return;
  std::vector<char> lost(L_, 0);
  for (int c : I.outages) lost[c] = 1;
  std::vector<int> source_at(B_, -1);
  for (const Unit& u : I.units) if (source_at[u.bus] < 0) source_at[u.bus] = int(source_.size()), source_.push_back(u.bus);
  std::vector<std::vector<std::pair<int, double>>> adj(B_ - 1);
  std::vector<double> diag(B_ - 1, 0);
  for (const Line& l : I.lines) {
    const int i = l.from - 1, j = l.to - 1;  // the first bus is the reference
    if (i == j) continue;
    if (i >= 0) diag[i] += l.susceptance;
    if (j >= 0) diag[j] += l.susceptance;
    if (i >= 0 && j >= 0) adj[i].push_back({j, -l.susceptance}), adj[j].push_back({i, -l.susceptance});
  }
  const Cholesky chol(adj, std::move(diag));
  isf_.resize(L_), lodf_.resize(L_), base_.assign(size_t(L_) * T_, 0), load_ = I.load;
  for (const Line& l : I.lines) normal_.insert(normal_.end(), l.normal.begin(), l.normal.end()), emergency_.insert(emergency_.end(), l.emergency.begin(), l.emergency.end());
  std::vector<std::vector<Outage>> effect(L_);        // by outage: the lines that it affects, in order
  std::vector<std::vector<double>> zs(crew ? crew->size() : 1), works(zs.size());
  share(crew, L_, 16, [&](int l, int member) {
    std::vector<double> &z = zs[member], &work = works[member];
    const Line& a = I.lines[l];
    if (a.from == a.to || (!lost[l] && !limited(a))) return;
    chol.solve(a.from - 1, a.to - 1, z, work);
    Factors& r = isf_[l];
    for (int part = 0; part < 2; ++part) {
      for (int b = 1; b < B_; ++b)
        if (const double v = a.susceptance * z[b - 1]; (source_at[b] < 0) == part && std::fabs(v) >= 0.005) r.at.push_back(part ? b : source_at[b]), r.f.push_back(v);
      if (part == 0) r.sources = r.at.size();
    }
    double* f = base_.data() + size_t(l) * T_;
    for (size_t k = 0; k < r.at.size(); ++k) {
      const double *d = load_.data() + size_t(k < r.sources ? source_[r.at[k]] : r.at[k]) * T_, v = r.f[k];
#pragma omp simd
      for (int t = 0; t < T_; ++t) f[t] -= v * d[t];
    }
    if (!lost[l]) return;
    auto angle = [&](int b) { return b ? z[b - 1] : 0.0; };
    const double self = a.susceptance * (angle(a.from) - angle(a.to));
    for (int m = 0; m < L_; ++m) {
      const Line& q = I.lines[m];
      const double v = m == l ? -1 : q.susceptance * (angle(q.from) - angle(q.to)) / (1 - self);
      if (std::fabs(v) >= 0.001 && limited(q)) effect[l].push_back({m, v});
    }
  });
  auto class_of = [](double f) { return std::clamp(-std::ilogb(f), 0, kClasses - 1); };
  constexpr int kLines = 64;
  share(crew, (L_ + kLines - 1) / kLines, 1, [&](int block, int) {
    const int first = block * kLines, last = std::min(L_, first + kLines);
    std::vector<int> from(L_);
    for (int c : I.outages) from[c] = int(std::lower_bound(effect[c].begin(), effect[c].end(), first, [](const Outage& o, int l) { return o.line < l; }) - effect[c].begin());
    auto each = [&](auto&& f) {
      for (int c : I.outages) for (size_t k = from[c]; k < effect[c].size() && effect[c][k].line < last; ++k) f(c, effect[c][k]);
    };
    each([&](int, const Outage& o) { ++lodf_[o.line].begin[class_of(o.f) + 1]; });
    for (int l = first; l < last; ++l) {
      Outages& a = lodf_[l];
      for (int k = 0; k < kClasses; ++k) a.begin[k + 1] += a.begin[k];
      a.all.resize(a.begin[kClasses]);
    }
    each([&](int c, const Outage& o) { Outages& a = lodf_[o.line]; a.all[a.begin[class_of(o.f)]++] = {c, o.f}; });
    for (int l = first; l < last; ++l) {
      auto& b = lodf_[l].begin;                       // each has moved on to the next one
      for (int k = kClasses; k > 0; --k) b[k] = b[k - 1];
      b[0] = 0;
    }
  });
}

void Network::factors(int line, int outage, std::vector<double>& f) const {
  f.assign(B_, 0);
  auto add = [&](double c, const Factors& r) { for (size_t k = 0; k < r.at.size(); ++k) f[k < r.sources ? source_[r.at[k]] : r.at[k]] += c * r.f[k]; };
  add(1, isf_[line]);
  if (outage < 0) return;
  const auto& all = lodf_[line].all;
  const auto it = std::find_if(all.begin(), all.end(), [&](const Outage& o) { return o.line == outage; });
  if (it == all.end()) return;
  add(it->f, isf_[outage]);
  for (double& v : f) if (std::fabs(v) < 1e-9) v = 0;  // the two parts often cancel, up to rounding
}

std::vector<Violation> Network::overloads(const double* inj, const double* overflow, double tol, int per_period, Crew* crew) const {
  const int T = T_;
  const int blocks = (T + kPeriods - 1) / kPeriods, width = blocks * kPeriods;
  // What is injected in addition to the loads: at the buses with units, and at few others (curtailment).
  std::vector<int> buses = source_, place(B_, -1);    // the place of a bus in this list
  for (size_t k = 0; k < buses.size(); ++k) place[buses[k]] = int(k);
  for (int b = 0; b < B_; ++b)
    if (const double *p = inj + size_t(b) * T, *d = load_.data() + size_t(b) * T; place[b] < 0 && !std::equal(p, p + T, d, [](double v, double w) { return v == -w; }))
      place[b] = int(buses.size()), buses.push_back(b);
  std::vector<double> store(buses.size() * width + kPeriods, 0.0);
  double* const more = store.data() + (kPeriods - reinterpret_cast<uintptr_t>(store.data()) / sizeof(double) % kPeriods) % kPeriods;  // a block to a cache line
  for (size_t k = 0; k < buses.size(); ++k)
    for (int t = 0; t < T; ++t) more[k * width + t] = inj[size_t(buses[k]) * T + t] + load_[size_t(buses[k]) * T + t];
  // These take megabytes, which cost more to allocate than to fill.
  static thread_local std::vector<double> flows, rooms;
  flows.resize(size_t(L_) * T), rooms.resize(size_t(L_) * T);
  double *const flow = flows.data(), *const room = rooms.data();
  std::vector<double> slack(L_), peak(L_, 0);
  std::vector<std::vector<Violation>> worst(L_);      // by period, empty if there is none
  auto note = [&](const Violation& v) {
    auto& w = worst[v.line];
    if (w.empty()) w.resize(T);
    if (v.amount > w[v.t].amount) w[v.t] = v;
  };
  share(crew, L_, 32, [&](int l, int) {
    double *f = flow + size_t(l) * T, *r = room + size_t(l) * T;
    const Factors& s = isf_[l];
    std::vector<std::pair<const double*, double>> rest;
    auto take = [&](size_t j) { rest.push_back({more + size_t(place[s.at[j]]) * width, s.f[j]}); };
    if (buses.size() > source_.size() + 50) {
      for (size_t j = s.sources; j < s.at.size(); ++j) if (place[s.at[j]] >= 0) take(j);
    } else {
      auto from = s.at.begin() + long(s.sources);     // both lists are in order
      for (size_t k = source_.size(); k < buses.size(); ++k)
        if (from = std::lower_bound(from, s.at.end(), buses[k]); from != s.at.end() && *from == buses[k]) take(size_t(from - s.at.begin()));
    }
    // `n` blocks of periods at a time, which stay in registers.
    auto add = [&](auto n, int k) {
      Block sum[n()] = {};
      const double* p = more + size_t(k) * kPeriods;
      for (size_t j = 0; j < s.sources; ++j) for (int i = 0; i < n(); ++i) sum[i] += s.f[j] * load(p + size_t(s.at[j]) * width + i * kPeriods);
      for (auto& [q, v] : rest) for (int i = 0; i < n(); ++i) sum[i] += v * load(q + (k + i) * kPeriods);
      for (int t = k * kPeriods; t < std::min(T, (k + n()) * kPeriods); ++t) f[t] = base_[size_t(l) * T + t] + sum[t / kPeriods - k][t % kPeriods];
    };
    int k = 0;
    for (; k + 3 <= blocks; k += 3) add(std::integral_constant<int, 3>(), k);
    for (; k < blocks; ++k) add(std::integral_constant<int, 1>(), k);
    const double *normal = normal_.data() + size_t(l) * T, *emergency = emergency_.data() + size_t(l) * T, *paid = overflow ? overflow + size_t(l) * T : nullptr;
    double least = kInf, top = 0, most = -kInf;
#pragma omp simd reduction(min : least) reduction(max : top, most)
    for (int t = 0; t < T; ++t) {
      const double o = paid ? paid[t] : 0, a = std::fabs(f[t]);
      r[t] = emergency[t] + o;
      least = std::min(least, r[t] + tol - a), top = std::max(top, a), most = std::max(most, a - normal[t] - o);
    }
    if (most > tol)
      for (int t = 0; t < T; ++t)
        if (const double over = std::fabs(f[t]) - normal[t] - (paid ? paid[t] : 0); over > tol) note({t, l, -1, f[t] > 0 ? 1 : -1, over});
    slack[l] = least, peak[l] = top;
  });
  double highest = 0;
  for (int c : I.outages) highest = std::max(highest, peak[c]);
  share(crew, L_, 32, [&](int l, int) {
    const double *f = flow + size_t(l) * T, *r = room + size_t(l) * T;
    const Outages& a = lodf_[l];
    int end = a.begin[1];                             // without the classes too small to matter
    for (int k = 1; k < kClasses && std::ldexp(highest, 1 - k) > slack[l]; ++k) end = a.begin[k + 1];
    for (int k = 0; k < end; ++k) {
      const auto [c, v] = a.all[k];
      if (c == l || std::fabs(v) * peak[c] <= slack[l]) continue;  // cannot be overloaded in any period
      const double* fc = flow + size_t(c) * T;
      double most = -kInf;
#pragma omp simd reduction(max : most)
      for (int t = 0; t < T; ++t) most = std::max(most, std::fabs(f[t] + v * fc[t]) - r[t]);
      if (most <= tol) continue;
      for (int t = 0; t < T; ++t) {
        const double p = f[t] + v * fc[t], over = std::fabs(p) - r[t];
        if (over > tol) note({t, l, c, p > 0 ? 1 : -1, over});
      }
    }
  });
  std::vector<Violation> r, at;
  for (int t = 0; t < T; ++t) {
    at.clear();
    for (const auto& w : worst) if (!w.empty() && w[t].amount > 0) at.push_back(w[t]);
    std::sort(at.begin(), at.end(), [](auto& a, auto& b) { return a.amount > b.amount; });
    if (int(at.size()) > per_period) at.resize(per_period);
    r.insert(r.end(), at.begin(), at.end());
  }
  return r;
}

}  // namespace uc
