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

#include "master_lp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "dense.hpp"

namespace uc {

// Brings the differences up to date and collects what else a solve needs to know about the columns.
void MasterLP::take_differences() {
  const int N = int(V_.cols->size()), n = n_;
  diff_.resize(N);
  share(V_.crew, N, 32, [&](int g, int) {
    const int K = int((*V_.cols)[g].size());
    auto& d = diff_[g];
    int known = d ? int(d->start.size()) - 1 : 0;
    // Start over if the key is no longer similar to the reference.
    if (known > 2) if (const int key = key_[g]; key >= known || 2 * size_t(d->start[key + 1] - d->start[key]) * size_t(known - 1) > d->entry.size()) known = 0;
    if (known == K && d) return;
    if (known == 0) d = std::make_shared<Differences>(), d->ref = key_[g], d->start = {0};
    else if (d.use_count() > 1) d = std::make_shared<Differences>(*d);
    const double* q = column({g, d->ref});
    for (int k = known; k < K; ++k) {
      if (k != d->ref) {
        const double* p = column({g, k});
        const size_t old = d->entry.size();
        d->entry.resize(old + size_t(n));
        Entry* e = d->entry.data() + old;
        for (int i = 0; i < n; ++i) {
          const double v = p[i] - q[i];
          *e = {i, v}, e += v != 0;
        }
        d->entry.resize(size_t(e - d->entry.data()));
      }
      d->start.push_back(int(d->entry.size()));
    }
  });
  D_.first.resize(N + 1), D_.cost.clear(), D_.banned.clear();
  D_.total.assign(n, 0);
  for (int g = 0; g < N; ++g) {
    const auto& cg = (*V_.cols)[g];
    const double* q = column({g, diff_[g]->ref});
#pragma omp simd
    for (int i = 0; i < n; ++i) D_.total[i] += q[i];
    D_.first[g] = int(D_.cost.size());
    for (const Column& c : cg) D_.cost.push_back(c.cost - cg[diff_[g]->ref].cost), D_.banned.push_back(c.banned);
  }
  D_.first[N] = int(D_.cost.size());
}

double MasterLP::cost(Var v) const {
  if (v.g >= 0) { const int j = D_.first[v.g] + v.k; return D_.cost[j] + (D_.banned[j] ? big_ : 0); }
  if (v.g == kUp) return hi_[v.k];
  if (v.g == kDown) return -lo_[v.k];
  return (*V_.aux)[v.k].cost;
}

double MasterLP::priced(int g, int k) const {
  // Four sums at a time; the additions of a single one would wait for each other.
  double s[4] = {};
  const Differences& D = *diff_[g];
  const Entry *e = D.entry.data() + D.start[k], *end = D.entry.data() + D.start[k + 1];
  const double* p = pi.data();
  for (; e + 4 <= end; e += 4) for (int q = 0; q < 4; ++q) s[q] += p[e[q].row] * e[q].v;
  for (; e < end; ++e) s[0] += p[e->row] * e->v;
  return cost({g, k}) - (s[0] + s[1] + s[2] + s[3]);
}

double MasterLP::reduced_cost(Var v) const {
  if (v.g >= 0) return priced(v.g, v.k) - priced(v.g, key_[v.g]);
  if (v.g == kUp) return hi_[v.k] - pi[v.k];
  if (v.g == kDown) return pi[v.k] - lo_[v.k];
  const Aux& a = (*V_.aux)[v.k];
  double d = a.cost;
  for (auto& [r, c] : a.coef) d -= pi[r] * c;
  return d;
}

// The column of a variable, for a unit's column relative to the key. Rows can come up twice.
template <class F>
void MasterLP::entries(Var v, F&& f) const {
  if (v.g >= 0) {
    const Differences& D = *diff_[v.g];
    const int q = key_[v.g];
    for (int e = D.start[v.k]; e < D.start[v.k + 1]; ++e) f(D.entry[e].row, D.entry[e].v);
    for (int e = D.start[q]; e < D.start[q + 1]; ++e) f(D.entry[e].row, -D.entry[e].v);
  }
  else if (v.g == kUp) f(v.k, 1.0);
  else if (v.g == kDown) f(v.k, -1.0);
  else for (auto& [r, c] : (*V_.aux)[v.k].coef) f(r, c);
}

double MasterLP::true_objective() const {
  double z = 0;
  for (int g = 0; g < int(key_.size()); ++g) {
    // The weights of a unit add up to one, so its reference counts in full.
    const Column& c = (*V_.cols)[g][key_[g]];
    z += c.cost - D_.cost[D_.first[g] + key_[g]] + key_val_[g] * cost({g, key_[g]});
  }
  for (int i = 0; i < n_; ++i) z += x_[i] * cost(basic_[i]);
  return z;
}

void MasterLP::through(const std::vector<double>& a, std::vector<double>& y) const {
  std::fill(y.begin(), y.begin() + n_, 0.0);
  double* out = y.data();
  const double* w[4];
  double c[4];
  int held = 0;                                      // four columns at a time, for fewer passes over y
  for (int r = 0; r < n_; ++r) {
    if (a[r] == 0) continue;
    if (at_[r] < 0) { y[home_[r]] += basic_[home_[r]].g == kUp ? a[r] : -a[r]; continue; }
    w[held] = col_of(at_[r]), c[held] = a[r];
    if (++held < 4) continue;
    held = 0;
    const double *p = w[0], *q = w[1], *s = w[2], *t = w[3], f = c[0], g = c[1], h = c[2], e = c[3];
#pragma omp simd
    for (int i = 0; i < n_; ++i) out[i] += f * p[i] + g * q[i] + h * s[i] + e * t[i];
  }
  for (int k = 0; k < held; ++k) {
    const double *p = w[k], f = c[k];
#pragma omp simd
    for (int i = 0; i < n_; ++i) out[i] += f * p[i];
  }
  if (!late_.count) return;
  double f[kLate] = {};
  for (int p = 0; p < tight_; ++p)
    if (const double c = a[row_at_[p]]; c != 0) for (int k = 0; k < late_.count; ++k) f[k] += c * late_.R[size_t(k) * stride_ + p];
  subtract(f, 1, y.data(), 0, n_);
}

// w -= Y f, where f has one element per late pivot.
void MasterLP::subtract(const double* f, size_t inc, double* w, int from, int to) const {
  const int m = late_.count;
  int k = 0;
  auto y = [&](int j) { return late_.Y.data() + size_t(j) * stride_; };
  for (; k + 4 <= m; k += 4) {
    const double a = f[k * inc], b = f[(k + 1) * inc], c = f[(k + 2) * inc], d = f[(k + 3) * inc];
    const double *p = y(k), *q = y(k + 1), *r = y(k + 2), *s = y(k + 3);
#pragma omp simd
    for (int i = from; i < to; ++i) w[i] -= a * p[i] + b * q[i] + c * r[i] + d * s[i];
  }
  for (; k < m; ++k) {
    const double a = f[k * inc], *p = y(k);
#pragma omp simd
    for (int i = from; i < to; ++i) w[i] -= a * p[i];
  }
}

void MasterLP::catch_up() {
  if (!late_.count) return;
  constexpr int kCols = 24, kSlots = 96;              // the part of Y in use stays in the fastest cache
  share(V_.crew, (tight_ + kCols - 1) / kCols, 1, [&](int b, int) {
    for (int i = 0; i < n_; i += kSlots)
      for (int p = b * kCols; p < std::min(tight_, (b + 1) * kCols); ++p) subtract(late_.R.data() + p, size_t(stride_), col_of(p), i, std::min(n_, i + kSlots));
  });
  late_.count = 0;
}

void MasterLP::widen(int n) {
  if (n <= stride_) return;
  const int wider = (n + n / 4 + 7) / 8 * 8;
  std::vector<double> W(size_t(wider) * size_t(std::max(tight_, 16)));
  for (int p = 0; p < tight_; ++p) std::copy_n(col_of(p), std::min(n_, stride_), W.data() + size_t(p) * wider);
  W_.swap(W), stride_ = wider;
}

void MasterLP::tighten(int row, int slot, double sign) {
  if (W_.size() < size_t(tight_ + 1) * stride_) W_.resize(size_t(tight_ + 1 + tight_ / 2) * stride_);
  std::fill_n(col_of(tight_), n_, 0.0);
  col_of(tight_)[slot] = sign;
  for (int k = 0; k < late_.count; ++k) late_.R[size_t(k) * stride_ + tight_] = 0;
  at_[row] = tight_++, row_at_.push_back(row);
}

void MasterLP::loosen(int row, int slot) {
  const int p = at_[row], last = --tight_;
  if (p != last) {
    std::copy_n(col_of(last), n_, col_of(p));
    for (int k = 0; k < late_.count; ++k) late_.R[size_t(k) * stride_ + p] = late_.R[size_t(k) * stride_ + last];
    row_at_[p] = row_at_[last], at_[row_at_[p]] = p;
  }
  row_at_.pop_back();
  at_[row] = -1, home_[row] = slot;
}

void MasterLP::compute_values() {
  // b minus the activity of the key columns, then through the inverse.
  tmp_.assign(V_.rhs, V_.rhs + n_);
  for (int i = 0; i < n_; ++i) tmp_[i] -= D_.total[i];
  for (size_t g = 0; g < key_.size(); ++g) {
    const Differences& D = *diff_[g];
    for (int e = D.start[key_[g]]; e < D.start[key_[g] + 1]; ++e) tmp_[D.entry[e].row] -= D.entry[e].v;
  }
  through(tmp_, x_);
  std::fill(key_val_.begin(), key_val_.end(), 1.0);
  for (int i = 0; i < n_; ++i) if (basic_[i].g >= 0) key_val_[basic_[i].g] -= x_[i];
}

void MasterLP::compute_prices() {
  catch_up();
  tmp_.resize(n_);
  for (int i = 0; i < n_; ++i) {
    const Var v = basic_[i];
    tmp_[i] = cost(v) - (v.g >= 0 ? cost({v.g, key_[v.g]}) : 0);
    if (v.g == kUp) pi[v.k] = tmp_[i];
    else if (v.g == kDown) pi[v.k] = -tmp_[i];
  }
  for (int p = 0; p < tight_; ++p) pi[row_at_[p]] = dense::dot(tmp_.data(), col_of(p), n_);
}

// A row can turn out to be violated in the other direction. Returns false if another variable than
// a slack is negative: the basis is not primal feasible.
bool MasterLP::turn_slacks() {
  catch_up();
  bool feasible = std::all_of(key_val_.begin(), key_val_.end(), [](double v) { return v > -1e-6; });
  for (int i = 0; i < n_; ++i) {
    if (x_[i] >= 0) continue;
    if (basic_[i].g != kUp && basic_[i].g != kDown) { feasible &= x_[i] > -1e-6; continue; }
    if (x_[i] > -1e-9) { x_[i] = 0; continue; }      // rounding; turning these over could go on forever
    basic_[i].g = basic_[i].g == kUp ? kDown : kUp, x_[i] = -x_[i];
    for (int p = 0; p < tight_; ++p) col_of(p)[i] = -col_of(p)[i];
  }
  return feasible;
}

// One step of iterative refinement: the reduced costs of the basic variables, through the inverse.
void MasterLP::refine_prices() {
  catch_up();
  tmp_.resize(n_);
  for (int i = 0; i < n_; ++i) tmp_[i] = reduced_cost(basic_[i]);
  for (int p = 0; p < tight_; ++p) pi[row_at_[p]] += dense::dot(tmp_.data(), col_of(p), n_);
  for (int i = 0; i < n_; ++i)
    if (const Var v = basic_[i]; v.g == kUp) pi[v.k] += tmp_[i];
    else if (v.g == kDown) pi[v.k] -= tmp_[i];
}

// Computes the inverse from scratch: Gauss-Jordan with partial pivoting on the tight rows of the
// structural columns, then the rows of the basic slacks from it.
bool MasterLP::refactor() {
  ++refactorizations;
  since_ = 0, late_.count = 0;
  const int n = n_;
  std::vector<int> slots;                            // of the structural variables
  at_.assign(n, 0);
  for (int i = 0; i < n; ++i) {
    if (basic_[i].g != kUp && basic_[i].g != kDown) slots.push_back(i);
    else if (at_[basic_[i].k] < 0) return false;     // both slacks of a row
    else at_[basic_[i].k] = -1, home_[basic_[i].k] = i;
  }
  const int s = int(slots.size());
  tight_ = s, row_at_.clear();
  if (W_.size() < size_t(s) * stride_) W_.resize(size_t(s) * stride_);
  for (int r = 0; r < n; ++r) if (at_[r] >= 0) at_[r] = int(row_at_.size()), row_at_.push_back(r);
  std::vector<double> B(size_t(s) * s), Inv(size_t(s) * s, 0);  // B[j] = basic column j in the tight rows
  for (int j = 0; j < s; ++j) {
    entries(basic_[slots[j]], [&](int r, double v) { if (at_[r] >= 0) B[size_t(j) * s + at_[r]] += v; });
    Inv[size_t(j) * s + j] = 1;
  }
  // Row operations E B = P: afterwards Inv holds E, and the inverse of B^T is read off its columns.
  std::vector<int> at(s, -1);                        // pivot row used for column c
  std::vector<char> used(s, 0);
  for (int c = 0; c < s; ++c) {
    int p = -1;
    double best = 1e-11;
    for (int j = 0; j < s; ++j) if (!used[j] && std::fabs(B[size_t(j) * s + c]) > best) best = std::fabs(B[size_t(j) * s + c]), p = j;
    if (p < 0) return false;
    used[p] = 1, at[c] = p;
    double *bp = B.data() + size_t(p) * s, *ip = Inv.data() + size_t(p) * s;
    const double inv = 1 / bp[c];
#pragma omp simd
    for (int i = 0; i < s; ++i) bp[i] *= inv, ip[i] *= inv;
    for (int j = 0; j < s; ++j) {
      if (j == p) continue;
      double *bj = B.data() + size_t(j) * s, *ij = Inv.data() + size_t(j) * s;
      const double f = bj[c];
      if (f == 0) continue;
#pragma omp simd
      for (int i = 0; i < s; ++i) bj[i] -= f * bp[i], ij[i] -= f * ip[i];
    }
  }
  for (int c = 0; c < s; ++c) {
    double* w = col_of(c);
    std::fill_n(w, n, 0.0);
    for (int j = 0; j < s; ++j) w[slots[j]] = Inv[size_t(at[c]) * s + j];
  }
  // The slack takes up what the structural variables leave of its row.
  for (int j = 0; j < s; ++j)
    entries(basic_[slots[j]], [&](int r, double v) {
      if (at_[r] >= 0) return;
      const int i = home_[r];
      const double f = basic_[i].g == kUp ? -v : v;
      for (int c = 0; c < s; ++c) col_of(c)[i] += f * col_of(c)[slots[j]];
    });
  return true;
}

// Makes the basic column in `slot` the key of its unit; the old key takes the slot.
void MasterLP::change_key(int g, int slot) {
  // Columns of the unit are stored relative to the key: a_j - a_old = (a_j - a_new) + (a_new - a_old).
  const int old = key_[g];
  touched_.clear();
  for (int i = 0; i < n_; ++i) if (basic_[i].g == g) touched_.push_back(i);
  for (int p = 0; p < tight_; ++p) {
    double *w = col_of(p), s = 0;
    for (int i : touched_) s += w[i];
    w[slot] = -s;
  }
  for (int k = 0; k < late_.count; ++k) {
    double *u = late_.Y.data() + size_t(k) * stride_, s = 0;
    for (int i : touched_) s += u[i];
    u[slot] = -s;
  }
  std::swap(x_[slot], key_val_[g]);
  key_[g] = basic_[slot].k, basic_[slot].k = old;
}

bool MasterLP::pivot(Var v, double d) {
  entries(v, [&](int r, double c) { a_[r] += c; });
  through(a_, y_);
  entries(v, [&](int r, double) { a_[r] = 0; });
  // Along the ray: x_i -= step * y_i; the key of unit h gains sum of its y_i; the key of the
  // entering column's own unit loses the step itself.
  touched_.clear();
  where_.resize(size_t(n_));
  int found = 0;                                     // (no branches in these loops, they could not be predicted)
  for (int i = 0; i < n_; ++i) where_[size_t(found)] = i, found += basic_[i].g >= 0;
  for (int j = 0; j < found; ++j) {
    const int i = where_[size_t(j)], h = basic_[i].g;
    if (dkey_[h] == 0) touched_.push_back(h);
    dkey_[h] += y_[i];
    if (dkey_[h] == 0) dkey_[h] = 1e-300;
  }
  if (v.g >= 0) {
    if (dkey_[v.g] == 0) touched_.push_back(v.g);
    dkey_[v.g] -= 1;
    if (dkey_[v.g] == 0) dkey_[v.g] = 1e-300;
  }
  // Two-pass ratio test for the variables that cannot become negative: the largest pivot among the ratios within a small tolerance.
  // Smaller pivots count as zero: 1e-7 for weights against weights, where a weight is worth 100 MW.
  const double tiny = v.g >= 0 ? 1e-7 : 1e-9;
  double limit = 1e300;
  const double *x = x_.data(), *y = y_.data();
  const Var* basic = basic_.data();
#pragma omp simd reduction(min : limit)
  for (int i = 0; i < n_; ++i) {
    const bool weight = basic[i].g >= 0, turns = (basic[i].g == kUp) | (basic[i].g == kDown);
    const double r = ((x[i] > 0 ? x[i] : 0.0) + (weight ? 1e-9 : 1e-7)) / y[i];
    const double q = (y[i] > (weight ? tiny : 100 * tiny)) & !turns ? r : 1e300;
    limit = q < limit ? q : limit;
  }
  for (int h : touched_) if (dkey_[h] < -tiny) limit = std::min(limit, (std::max(key_val_[h], 0.0) + 1e-9) / -dkey_[h]);
  int slot = -1, unit = -1;
  double best = 0, step = 1e300;
#pragma omp simd reduction(max : best)
  for (int i = 0; i < n_; ++i) {
    const bool turns = (basic[i].g == kUp) | (basic[i].g == kDown);
    const double q = (y[i] > (basic[i].g >= 0 ? tiny : 100 * tiny)) & !turns & ((x[i] > 0 ? x[i] : 0.0) <= limit * y[i]) ? y[i] : 0.0;
    best = q > best ? q : best;
  }
  if (best > 0) {
    for (int i = 0; slot < 0; ++i) if (y[i] == best && basic[i].g != kUp && basic[i].g != kDown && std::max(x[i], 0.0) <= limit * y[i]) slot = i;
    step = std::max(x[slot], 0.0) / best;
  }
  for (int h : touched_)
    if (dkey_[h] < -tiny && std::max(key_val_[h], 0.0) <= -limit * dkey_[h] && -dkey_[h] > best) best = -dkey_[h], unit = h, slot = -1, step = std::max(key_val_[h], 0.0) / -dkey_[h];
  // A slack that reaches zero can go on as the slack in the other direction. That costs more by the width of the row's box, so the
  // step ends where it does not pay any more. (Otherwise the row would soon return to the basis, by another pivot.)
  turning_.clear();
  found = 0;
  for (int i = 0; i < n_; ++i) where_[size_t(found)] = i, found += ((basic[i].g == kUp) | (basic[i].g == kDown)) & (y[i] > 100 * tiny) & (x[i] < step * y[i]);
  for (int j = 0; j < found; ++j) { const int i = where_[size_t(j)]; turning_.push_back({std::max(x[i], 0.0) / y[i], i}); }
  std::sort(turning_.begin(), turning_.end());
  double slope = d;
  size_t turned = 0;
  for (; turned < turning_.size(); ++turned) {
    const auto [ratio, i] = turning_[turned];
    const double w = hi_[basic[i].k] - lo_[basic[i].k], next = slope + w * y[i];
    if (next >= 0) { slot = i, unit = -1, step = ratio; break; }
    slope = next;
  }
  for (int h : touched_) {
    if (slot >= 0 || unit >= 0) key_val_[h] += step * dkey_[h];
    dkey_[h] = 0;
  }
  if (slot < 0 && unit < 0) {
    if (v.g == kUp || v.g == kDown) ray.push_back(v.k);
    for (int i = 0; i < n_; ++i) if ((basic_[i].g == kUp || basic_[i].g == kDown) && std::fabs(y_[i]) > tiny) ray.push_back(basic_[i].k);
    return false;
  }
  objective += step * d;
  if (turned > 0) {
    wr_.assign(tight_, 0);
    double late[kLate] = {};
    for (size_t j = 0; j < turned; ++j) {
      const auto [ratio, i] = turning_[j];
      Var& o = basic_[i];
      const double w = hi_[o.k] - lo_[o.k];
      objective += (step - ratio) * w * y_[i];
      for (int k = 0; k < late_.count; ++k) { double& u = late_.Y[size_t(k) * stride_ + i]; late[k] -= w * u, u = -u; }
      o.g = o.g == kUp ? kDown : kUp, pi[o.k] = o.g == kUp ? hi_[o.k] : lo_[o.k];
      x_[i] = -x_[i], y_[i] = -y_[i];
    }
    for (int p = 0; p < tight_; ++p) {
      double *w = col_of(p), c = 0;
      for (size_t j = 0; j < turned; ++j) { const int i = turning_[j].second, k = basic_[i].k; c -= (hi_[k] - lo_[k]) * w[i], w[i] = -w[i]; }
      wr_[p] = c;
    }
    for (int k = 0; k < late_.count; ++k) {
      const double g = late[k], *r = late_.R.data() + size_t(k) * stride_;
      if (g == 0) continue;
#pragma omp simd
      for (int p = 0; p < tight_; ++p) wr_[p] -= g * r[p];
    }
    for (int p = 0; p < tight_; ++p) pi[row_at_[p]] += wr_[p];
    d = slope;
  }
#pragma omp simd
  for (int i = 0; i < n_; ++i) x_[i] -= step * y_[i];
  ++pivots, ++since_;
  if (unit >= 0) {
    // A key leaves. Pass the role on to another basic column of the unit, if there is one.
    int other = -1;
    for (int i = 0; i < n_; ++i) if (basic_[i].g == unit && (other < 0 || std::fabs(y_[i]) > std::fabs(y_[other]))) other = i;
    if (other < 0) {                                 // only the entering column can replace it
      key_[unit] = v.k, key_val_[unit] = step;
      return true;                                   // working basis and prices stay the same
    }
    // y of the slot after the swap: y' = -(sum of the unit's y), plus the entering column's shift.
    double s = 0;
    for (int i = 0; i < n_; ++i) if (basic_[i].g == unit) s += y_[i];
    y_[other] = -s + (v.g == unit ? 1 : 0);
    change_key(unit, other);
    slot = other;
  }
  const double piv = y_[slot];
  if (std::fabs(piv) < 1e-10) { since_ = 1 << 20; return false; }
  if (const Var o = basic_[slot]; o.g == kUp || o.g == kDown) tighten(o.k, slot, o.g == kUp ? 1 : -1);
  const double f = d / piv;
  wr_.resize(tight_);
  for (int p = 0; p < tight_; ++p) {
    if (p + 8 < tight_) __builtin_prefetch(col_of(p + 8) + slot);
    wr_[p] = col_of(p)[slot];
  }
  for (int k = 0; k < late_.count; ++k) {
    const double g = late_.Y[size_t(k) * stride_ + slot], *r = late_.R.data() + size_t(k) * stride_;
#pragma omp simd
    for (int p = 0; p < tight_; ++p) wr_[p] -= g * r[p];
  }
  for (int p = 0; p < tight_; ++p) pi[row_at_[p]] += f * wr_[p], wr_[p] /= piv;
  if (late_.count > 0 || size_t(n_) * tight_ > kSmall) {
    const size_t a = size_t(late_.count++) * stride_;
    if (late_.Y.size() < size_t(kLate) * stride_) late_.Y.resize(size_t(kLate) * stride_), late_.R.resize(size_t(kLate) * stride_);
    std::copy_n(y_.data(), n_, late_.Y.data() + a), std::copy_n(wr_.data(), tight_, late_.R.data() + a);
    late_.Y[a + slot] -= 1;
    if (late_.count == kLate) catch_up();
  } else {
    for (int p = 0; p < tight_; ++p) {
      const double c = wr_[p];
      if (c == 0) continue;
      double* w = col_of(p);
#pragma omp simd
      for (int i = 0; i < n_; ++i) w[i] -= c * y[i];
      w[slot] = c;
    }
  }
  basic_[slot] = v, x_[slot] = step;
  if (v.g == kUp || v.g == kDown) loosen(v.k, slot);
  return true;
}

bool MasterLP::solve(const View& v, const double* lo, const double* hi, double tol, int max_pivots, double accuracy, double base) {
  V_ = v, lo_ = lo, hi_ = hi, ray.clear();
  const int N = int(v.cols->size()), n = v.n;
  auto& cols = *v.cols;
  // Banned columns leave the basis under a penalty that starts small and grows while they still have
  // weight: a large one at once would throw the multipliers far off, and with them most of the basis.
  // Where power or reserve cannot be had, prices are extreme, and it takes more than any usual cost.
  const double strict = 1e13;
  big_ = base != 0 ? std::min(1e8, 1e-4 * std::fabs(base)) : 1e8;
  if (!ready()) {
    n_ = n;
    late_.count = 0;
    key_.assign(N, -1), key_val_.assign(N, 1), dkey_.assign(N, 0);
    basic_.resize(n), x_.resize(n), pi.assign(n, 0);
    // Start from the heaviest columns and slacks.
    for (int g = 0; g < N; ++g)
      for (int k = 0; k < int(cols[g].size()); ++k)
        if (!cols[g][k].banned && (key_[g] < 0 || cols[g][k].theta > cols[g][key_[g]].theta)) key_[g] = k;
    tight_ = 0, row_at_.clear(), at_.assign(n, -1), home_.resize(n);
    widen(n);
    for (int i = 0; i < n; ++i) basic_[i] = {kUp, i}, home_[i] = i;
    take_differences();
    compute_values();
    for (int i = 0; i < n; ++i) if (x_[i] < 0) basic_[i].g = kDown, x_[i] = -x_[i];
    since_ = 0;
  } else {
    take_differences();
  }
  a_.assign(n, 0), y_.resize(n);
  // Largest violation of the rows by the current basic solution, relative to the right-hand side.
  auto inaccurate = [&] {
    compute_values();                                // leaves b minus the key columns in tmp_
    double scale = 1;
    for (int i = 0; i < n; ++i) scale = std::max(scale, std::fabs(v.rhs[i]));
    for (int i = 0; i < n; ++i) {
      if (x_[i] == 0) continue;
      entries(basic_[i], [&](int r, double c) { tmp_[r] -= x_[i] * c; });
    }
    double err = 0;
    for (int r = 0; r < n; ++r) err = std::max(err, std::fabs(tmp_[r]));
    return err > 1e-9 * scale;
  };
  // Basic variables must have reduced cost zero, otherwise the multipliers are off.
  auto wrong_prices = [&] {
    double err = 0, scale = 1;
    for (const Var& b : basic_) {
      if (b.g >= 0 && D_.banned[D_.first[b.g] + b.k]) continue;
      const double c = cost(b);
      scale = std::max(scale, std::fabs(c)), err = std::max(err, std::fabs(reduced_cost(b)));
    }
    return err > 1e-9 * scale + 0.01 * tol;
  };
  auto restart = [&] {
    if (!refactor()) return false;
    compute_values();
    const bool feasible = turn_slacks();
    compute_prices();
    return feasible;
  };
  if (stale_ && !refactor()) { clear(); return solve(v, lo, hi, tol, max_pivots, accuracy, base); }
  stale_ = false;
  compute_values();
  if (!turn_slacks()) { clear(); return solve(v, lo, hi, tol, max_pivots, accuracy, base); }
  compute_prices();
  objective = true_objective();
  const long stop = pivots + max_pivots;
  const double unit_mw = 100;  // slacks are measured in lots of this size when compared with columns
  struct Cand { Var v; double d; };
  std::vector<Cand> list;
  std::vector<Cand> per(N);
  // Auxiliary variables count with their whole range: the Lagrangian value of the multipliers loses
  // that much if a reduced cost is slightly negative.
  std::vector<double> lot(v.aux->size());
  for (size_t j = 0; j < lot.size(); ++j) lot[j] = std::max(unit_mw, (*v.aux)[j].ub);
  auto lots = [&](const Var& c) { return c.g >= 0 ? 1.0 : c.g == kAux ? lot[c.k] : unit_mw; };
  bool optimal = false, fresh = true;
  int rejected = 0;
  // Degenerate pivots can cycle. While the objective stalls, the entering variable is drawn at random
  // from the candidates.
  double level = objective;
  long stalled = 0;
  while (pivots < stop && !(v.halt && *v.halt)) {
    // Full pricing: the best column of every unit, all slacks, all aux variables.
    ++pricings;
    share(v.crew, N, 64, [&](int g, int) {
      per[g].d = 0;
      const int f = D_.first[g], K = D_.first[g + 1] - f;
      if (K < 2) return;
      const double m = priced(g, key_[g]);
      for (int k = 0; k < K; ++k) {
        if (D_.banned[f + k] || k == key_[g]) continue;
        if (const double d = priced(g, k) - m; d < per[g].d) per[g] = {{g, k}, d};
      }
    });
    list.clear();
    double promise = 0;                              // bounds the improvement still possible from the units
    for (int g = 0; g < N; ++g) if (promise -= per[g].d; per[g].d < -tol) list.push_back(per[g]);
    const size_t units = list.size();
    for (int i = 0; i < n; ++i) {
      if (const double d = (hi[i] - pi[i]) * unit_mw; d < -tol) list.push_back({{kUp, i}, d});
      if (const double d = (pi[i] - lo[i]) * unit_mw; d < -tol) list.push_back({{kDown, i}, d});
    }
    for (int j = 0; j < int(v.aux->size()); ++j)
      if (const double d = reduced_cost({kAux, j}) * lot[j]; d < -tol) list.push_back({{kAux, j}, d});
    if (list.size() == units && promise <= accuracy * (objective - base)) list.clear();
    if (list.empty() && big_ < strict) {
      double banned = 0;
      for (int g = 0; g < N; ++g) if (cols[g][key_[g]].banned) banned += std::max(0.0, key_val_[g]);
      for (int i = 0; i < n; ++i) if (basic_[i].g >= 0 && cols[basic_[i].g][basic_[i].k].banned) banned += std::max(0.0, x_[i]);
      if (banned > 1e-9) {
        big_ = std::min(strict, 10 * big_);
        compute_prices();
        objective = true_objective();
        level = objective, stalled = 0;
        continue;
      }
    }
    if (list.empty()) {
      if (!fresh && since_ > 0) {                    // confirm with a fresh inverse
        fresh = true;
        bool bad = inaccurate();
        if (!bad) bad = !turn_slacks(), compute_prices(), bad |= wrong_prices();
        if (bad) {
          if (!restart()) break;
          for (int k = 0; k < 3 && (bad = wrong_prices()); ++k) refine_prices();
          if (bad && wrong_prices()) break;          // the basis is close to singular
        }
        continue;
      }
      optimal = true;
      break;
    }
    fresh = false;
    const size_t cap = size_t(std::max(20, n / 2));
    if (list.size() > cap) {
      std::nth_element(list.begin(), list.begin() + long(cap), list.end(), [](auto& a, auto& b) { return a.d < b.d; });
      list.resize(cap);
    }
    const double first = std::min_element(list.begin(), list.end(), [](auto& a, auto& b) { return a.d < b.d; })->d;
    // Minor iterations on the candidates.
    while (pivots < stop && !(v.halt && *v.halt)) {
      int b = -1;
      double bd = std::min(-tol, 0.05 * first);
      for (size_t i = 0; i < list.size();) {
        const Var c = list[i].v;
        double d = reduced_cost(c);
        if (c.g >= 0 && c.k == key_[c.g]) d = 0;
        const double s = d * lots(c);
        if (s > -tol) { list[i] = list.back(), list.pop_back(); continue; }
        list[i].d = d;
        if (stalled > std::max(100, n) ? s < bd * double(rng_() % 1024) / 1024 : s < bd) bd = s, b = int(i);
        ++i;
      }
      if (b < 0) break;
      const Cand c = list[b];
      list[b] = list.back(), list.pop_back();
      const bool ok = pivot(c.v, c.d);
      if (!ray.empty()) { catch_up(); return false; }
      if (objective < level - 1e-9 * std::fabs(level)) level = objective, stalled = 0;
      else ++stalled;
      if (!ok && ++rejected > 50) { catch_up(); return false; }
      if (!ok || (since_ >= 200 && (since_ = 0, inaccurate()))) { if (!restart()) { clear(); return false; } }
    }
  }
  catch_up();
  compute_values();
  objective = true_objective();
  return optimal;
}

MasterLP::Basis MasterLP::basis() const {
  Basis b{key_, {}};
  for (const Var& v : basic_) b.basic.push_back({v.g, v.k});
  return b;
}

void MasterLP::set_basis(const View& v, const Basis& b) {
  n_ = v.n, key_ = b.key, basic_.clear();
  for (auto [g, k] : b.basic) basic_.push_back({g, k});
  key_val_.assign(key_.size(), 1), dkey_.assign(key_.size(), 0);
  x_.assign(n_, 0), pi.assign(n_, 0), at_.assign(n_, -1), home_.assign(n_, 0);
  tight_ = 0, row_at_.clear(), late_.count = 0, stale_ = true, diff_.clear();
  widen(n_);
}

void MasterLP::store(const View& v) {
  auto& cols = *v.cols;
  for (auto& cg : cols) for (auto& c : cg) c.theta = 0;
  slack.assign(n_, 0), aux_val.assign(v.aux->size(), 0);
  // Traces of a column are rounding errors, or left over from before it was banned. They would pass for
  // a part of the solution.
  auto weight = [](double x) { return x > 1e-9 ? x : 0; };
  for (size_t g = 0; g < key_.size(); ++g) cols[g][key_[g]].theta = weight(key_val_[g]);
  for (int i = 0; i < n_; ++i) {
    const Var b = basic_[i];
    const double val = std::max(0.0, x_[i]);
    if (b.g >= 0) cols[b.g][b.k].theta = weight(val);
    else if (b.g == kUp) slack[b.k] += val;
    else if (b.g == kDown) slack[b.k] -= val;
    else aux_val[b.k] = val;
  }
}

void MasterLP::row_added(const View& v) {
  diff_.clear();
  if (!ready()) return;
  V_ = v;
  // The new row starts with a slack in the basis; its sign is settled by the next solve.
  const int n = n_++;
  double res = V_.rhs[n];
  for (size_t g = 0; g < key_.size(); ++g) res -= column({int(g), key_[g]})[n];
  widen(n + 1);
  std::vector<double> last(tight_, 0);
  for (int i = 0; i < n; ++i) {
    const Var v = basic_[i];
    double c = 0;                                    // activity of the basic column in the new row
    if (v.g >= 0) c = column(v)[n] - column({v.g, key_[v.g]})[n];
    else if (v.g == kAux) for (auto& [q, f] : (*V_.aux)[v.k].coef) c += q == n ? f : 0;
    if (c == 0) continue;
    res -= c * x_[i];
    for (int p = 0; p < tight_; ++p) last[p] -= c * col_of(p)[i];
  }
  for (int p = 0; p < tight_; ++p) col_of(p)[n] = res < 0 ? -last[p] : last[p];
  basic_.push_back({res >= 0 ? kUp : kDown, n}), x_.push_back(std::fabs(res)), pi.push_back(0), at_.push_back(-1), home_.push_back(n);
}

bool MasterLP::can_drop_row(int i) const {
  if (!ready()) return true;
  for (const Var& v : basic_) if (v.k == i && (v.g == kUp || v.g == kDown)) return true;
  return false;
}

void MasterLP::rows_removed(const std::vector<int>& map) {
  diff_.clear();
  if (!ready()) return;
  // The slack of a removed row is basic, so its row and column of the inverse simply disappear.
  int m = 0;
  std::vector<int> home(n_, 0);
  for (int i = 0; i < n_; ++i) {
    Var v = basic_[i];
    if (v.g == kUp || v.g == kDown) { if (map[v.k] < 0) continue; v.k = map[v.k]; }
    if (v.g == kUp || v.g == kDown) home[v.k] = m;
    if (m != i) for (int p = 0; p < tight_; ++p) col_of(p)[m] = col_of(p)[i];
    basic_[m] = v, x_[m++] = x_[i];
  }
  std::vector<double> prices(m, 0);
  std::vector<int> at(m, -1);
  for (int r = 0; r < n_; ++r) if (map[r] >= 0) prices[map[r]] = pi[r], at[map[r]] = at_[r];
  for (int r = 0; r < m; ++r) if (at[r] >= 0) row_at_[at[r]] = r;
  home.resize(m);
  n_ = m, pi.swap(prices), at_.swap(at), home_.swap(home);
  basic_.resize(m), x_.resize(m);
}

bool MasterLP::is_basic(int g, int k) const {
  if (!ready()) return false;
  if (key_[g] == k) return true;
  for (const Var& v : basic_) if (v.g == g && v.k == k) return true;
  return false;
}

void MasterLP::columns_moved(int g, const std::vector<int>& map) {
  if (!diff_.empty() && diff_[g]) {
    const Differences& old = *diff_[g];
    std::shared_ptr<Differences> d;
    if (old.ref < int(map.size()) && map[old.ref] >= 0) {
      d = std::make_shared<Differences>(), d->ref = map[old.ref], d->start = {0};
      for (size_t k = 0; k + 1 < old.start.size(); ++k) {
        if (map[k] < 0) continue;
        d->entry.insert(d->entry.end(), old.entry.begin() + old.start[k], old.entry.begin() + old.start[k + 1]);
        d->start.push_back(int(d->entry.size()));
      }
    }
    diff_[g] = std::move(d);
  }
  if (!ready()) return;
  key_[g] = map[key_[g]];
  for (Var& v : basic_) if (v.g == g) v.k = map[v.k];
}

}  // namespace uc
