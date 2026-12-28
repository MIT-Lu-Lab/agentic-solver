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

// Block-sparse symmetric indefinite solver for matrices with one dense 4x4 tile
// per graph node: P K P' = L D L', D block diagonal with 4x4 (symmetric) pivots.
//
// Multifrontal, static ordering. Inertia follows from the 4x4 pivots by
// Sylvester's law, so no numerical pivoting across nodes is ever performed;
// callers are expected to use iterative refinement / regularization.
//
// Tiles are column-major. Elimination runs in double precision (stiff bounds need it). The
// finished factor is stored in double precision if it then fits in cache, else in single
// precision, which costs more correction steps but halves the memory traffic.
//
// The four power grid solvers (acopf, scopf, flexible-scopf, ac-unit-commitment) all use this file. A change here affects
// each of them.
#pragma once
#include <atomic>
#include <mutex>
#include <sched.h>
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace kkt {

constexpr int T = 16;  // numbers per tile

template <class X>
struct AlignedBuf {
  X* p = nullptr;
  size_t n = 0;
  AlignedBuf() = default;
  AlignedBuf(const AlignedBuf&) = delete;
  AlignedBuf& operator=(const AlignedBuf&) = delete;
  AlignedBuf(AlignedBuf&& o) noexcept : p(o.p), n(o.n) {
    o.p = nullptr;
    o.n = 0;
  }
  void resize(size_t m) {
    if (m <= n) return;
    X* q = static_cast<X*>(std::aligned_alloc(64, ((m * sizeof(X) + 63) / 64) * 64));
    if (p) {
      std::memcpy(static_cast<void*>(q), p, n * sizeof(X));
      std::free(p);
    }
    n = m;
    p = q;
  }
  void renew(size_t m) {
    if (m > n) {
      std::free(p);
      p = nullptr;
      n = 0;
      resize(m);
    }
  }  // contents are lost
  ~AlignedBuf() { std::free(p); }
  X* data() { return p; }
  X& operator[](size_t i) { return p[i]; }
  const X& operator[](size_t i) const { return p[i]; }
};

// ----------------------------------------------------------------- threads --
// Spinning barrier for the short phases inside a parallel front.
struct SpinBarrier {
  alignas(64) std::atomic<int> cnt{0};
  alignas(64) std::atomic<int> gen{0};
  void wait(int n) {
    const int g = gen.load(std::memory_order_acquire);
    if (cnt.fetch_add(1, std::memory_order_acq_rel) == n - 1) {
      cnt.store(0, std::memory_order_relaxed);
      gen.store(g + 1, std::memory_order_release);
      return;
    }
    for (int k = 0; gen.load(std::memory_order_acquire) == g; ++k) {
      _mm_pause();
      if (k > 20000) sched_yield();  // only if the cores are oversubscribed
    }
  }
};

// One team of threads kept alive for a whole solve. Between jobs the workers spin, so starting
// and ending a job costs a few hundred nanoseconds instead of an OpenMP fork and join.
struct Pool {
  int n = 1;
  bool active = false;
  void (*fn)(void*, int) = nullptr;
  void* arg = nullptr;
  alignas(64) std::atomic<unsigned> gen{0};
  alignas(64) std::atomic<int> left{0};
  template <class C>
  static void spin(C done) {
    for (int k = 0; !done(); ++k) {
      _mm_pause();
      if (k > 20000) sched_yield();
    }
  }
  template <class F>
  void run(F& f) {
    if (n == 1) {
      f(0);
      return;
    }
    if (!active) {
#pragma omp parallel num_threads(n)
      f(omp_get_thread_num());
      return;
    }
    fn = [](void* a, int t) { (*static_cast<F*>(a))(t); };
    arg = const_cast<void*>(static_cast<const void*>(&f));
    left.store(n - 1, std::memory_order_relaxed);
    gen.fetch_add(1, std::memory_order_release);
    f(0);
    spin([&] { return left.load(std::memory_order_acquire) == 0; });
  }
  // run body() on the calling thread while the others serve its run() calls
  template <class F>
  void region(int threads, F body) {
    n = threads;
    if (n == 1) {
      body();
      return;
    }
    gen.store(0);
    fn = nullptr;
#pragma omp parallel num_threads(n)
    {
      const int me = omp_get_thread_num();
      if (me == 0) {
        active = true;
        body();
        active = false;
        fn = nullptr;
        gen.fetch_add(1, std::memory_order_release);
      } else {
        for (unsigned g = 0;;) {
          spin([&] { return gen.load(std::memory_order_acquire) != g; });
          ++g;
          if (!fn) break;
          fn(arg, me);
          left.fetch_sub(1, std::memory_order_release);
        }
      }
    }
  }
};

// Tasks split into one contiguous range per thread, so that a thread finds its own data in
// cache every time. A thread whose range is empty takes work from the others.
struct OwnerQueue {
  struct alignas(64) Slot {
    std::atomic<int> next{0};
    int end = 0;
  };
  std::vector<Slot> q;
  void reset(const std::vector<int>& part) {
    if (q.size() + 1 != part.size()) q = std::vector<Slot>(part.size() - 1);
    for (size_t t = 0; t < q.size(); ++t) {
      q[t].next.store(part[t], std::memory_order_relaxed);
      q[t].end = part[t + 1];
    }
  }
  int pop(int me, int np) {
    for (int k = 0; k < np; ++k) {
      Slot& s = q[(me + k) % np];
      if (s.next.load(std::memory_order_relaxed) >= s.end) continue;
      const int t = s.next.fetch_add(1, std::memory_order_relaxed);
      if (t < s.end) return t;
    }
    return -1;
  }
};

// ---------------------------------------------------------------- ordering --
// Greedy elimination ordering on the explicit elimination graph. Grid graphs have tiny fronts, so
// explicit cliques are cheap and give exact column structures. After a node is eliminated, its
// neighbors that see nothing else are eliminated with it (mass elimination). The score is
// degree + FILL * (approximate fill), the fill being all pairs of neighbors minus those of
// the clique just formed (Rothberg and Eisenstat 1998); FILL = 0 is minimum degree.
struct Ordering {
  std::vector<int> perm;  // perm[k] = original node eliminated k-th
  std::vector<int> list;  // neighbors at elimination: list[beg[v] .. beg[v] + len[v])
  std::vector<int64_t> beg;
  std::vector<int> len;
};

inline Ordering order_nodes(int n, const std::vector<int>& xadj, const std::vector<int>& adj, int FILL) {
  Ordering o;
  o.perm.reserve(n);
  auto& beg = o.beg;
  auto& len = o.len;
  auto& A = o.list;
  beg.resize(n);
  len.resize(n);
  std::vector<int> cap(n);
  int64_t top = 0;
  A.resize((size_t)xadj[n] * 5 + 1024);
  for (int v = 0; v < n; ++v) {
    beg[v] = top;
    len[v] = cap[v] = xadj[v + 1] - xadj[v];
    std::copy(adj.begin() + xadj[v], adj.begin() + xadj[v + 1], A.begin() + top);
    std::sort(A.begin() + top, A.begin() + top + len[v]);
    top += len[v];
  }
  // buckets by score, with a two-level bitmap to find the smallest non-empty one
  constexpr int K = 1 << 14;
  std::vector<int> head(K, -1), nxt(n, -1), prv(n, -1), key(n);
  std::vector<uint64_t> b0(K >> 6, 0), b1(K >> 12, 0);
  auto score = [&](int64_t d, int64_t c) {
    const int64_t k = d + FILL * (d * (d - 1) - c * (c - 1)) / 2;
    return (int)std::min<int64_t>(k, K - 1);
  };
  auto ins = [&](int v, int k) {
    key[v] = k;
    nxt[v] = head[k];
    prv[v] = -1;
    if (head[k] >= 0) prv[head[k]] = v;
    head[k] = v;
    b0[k >> 6] |= 1ull << (k & 63);
    b1[k >> 12] |= 1ull << ((k >> 6) & 63);
  };
  auto del = [&](int v) {
    const int k = key[v];
    if (prv[v] >= 0)
      nxt[prv[v]] = nxt[v];
    else
      head[k] = nxt[v];
    if (nxt[v] >= 0) prv[nxt[v]] = prv[v];
    if (head[k] < 0 && !(b0[k >> 6] &= ~(1ull << (k & 63)))) b1[k >> 12] &= ~(1ull << ((k >> 6) & 63));
  };
  auto first = [&] {
    for (size_t q = 0;; ++q)
      if (b1[q]) {
        const int w = (int)(q << 6) + __builtin_ctzll(b1[q]);
        return (w << 6) + __builtin_ctzll(b0[w]);
      }
  };
  for (int v = n - 1; v >= 0; --v) ins(v, score(len[v], 0));
  std::vector<int> mark(n, -1), E, Rl, tmp(n);
  std::vector<char> gone(n, 0);
  while ((int)o.perm.size() < n) {
    const int v = head[first()], d = len[v], stamp = (int)o.perm.size();
    del(v);
    gone[v] = 1;
    o.perm.push_back(v);
    int* nb = &A[beg[v]];
    for (int i = 0; i < d; ++i) mark[nb[i]] = stamp;
    mark[v] = stamp;
    E.clear();
    Rl.clear();
    for (int i = 0; i < d; ++i) {
      const int u = nb[i];
      bool in = len[u] <= d;  // u sees only v and its neighbors
      if (in)
        for (const int *p = &A[beg[u]], *e = p + len[u]; p < e; ++p)
          if (mark[*p] != stamp) {
            in = false;
            break;
          }
      (in ? E : Rl).push_back(u);
    }
    const int ne = (int)E.size(), nr = (int)Rl.size();
    std::copy(E.begin(), E.end(), nb);
    std::copy(Rl.begin(), Rl.end(), nb + ne);
    for (int i = 0; i < ne; ++i) {
      const int u = E[i];
      del(u);
      gone[u] = 1;
      o.perm.push_back(u);
      beg[u] = beg[v] + i + 1;
      len[u] = d - i - 1;
    }
    const int64_t bR = beg[v] + ne;
    for (int j = 0; j < nr; ++j) {
      const int u = Rl[j];
      const int need = len[u] + nr;
      if (top + 2 * (int64_t)need > (int64_t)A.size()) A.resize(A.size() * 3 / 2 + 2 * (size_t)need);
      const int *a = &A[beg[u]], *ae = a + len[u], *b = &A[bR], *be = b + nr;
      int* t = tmp.data();
      while (a < ae && b < be) {
        const int x = *a, y = *b;
        const int z = x < y ? x : y;
        a += x <= y;
        b += y <= x;
        *t = z;
        t += z != u && !gone[z];
      }
      for (; a < ae; ++a) {
        *t = *a;
        t += !gone[*a];
      }
      for (; b < be; ++b) {
        *t = *b;
        t += *b != u;
      }
      const int m = (int)(t - tmp.data());
      if (m > cap[u]) {
        cap[u] = m + m / 4 + 2;
        beg[u] = top;
        top += cap[u];
      }
      std::copy(tmp.data(), t, A.begin() + beg[u]);
      len[u] = m;
      const int k = score(m, nr - 1);
      if (k != key[u]) {
        del(u);
        ins(u, k);
      }
    }
  }
  return o;
}

// ----------------------------------------------------------------- kernels --
// A tile in registers. bcast(p): the column p in all four columns. pick<r>(a): row r of each
// column of a, repeated down that column.
#ifdef __AVX512F__
struct Tv {
  __m512d a, b;
};
struct Cv {
  __m512d v;
};  // a column, repeated
inline Tv tload(const double* p) { return {_mm512_load_pd(p), _mm512_load_pd(p + 8)}; }
inline Tv tzero() { return {_mm512_setzero_pd(), _mm512_setzero_pd()}; }
inline void tstore(double* p, Tv t) {
  _mm512_store_pd(p, t.a);
  _mm512_store_pd(p + 8, t.b);
}
inline Tv tadd(Tv x, Tv y) { return {_mm512_add_pd(x.a, y.a), _mm512_add_pd(x.b, y.b)}; }
inline Tv tmul(Cv x, Tv y) { return {_mm512_mul_pd(x.v, y.a), _mm512_mul_pd(x.v, y.b)}; }
inline Tv tfma(Cv x, Tv y, Tv c) { return {_mm512_fmadd_pd(x.v, y.a, c.a), _mm512_fmadd_pd(x.v, y.b, c.b)}; }
inline Tv tfnma(Cv x, Tv y, Tv c) { return {_mm512_fnmadd_pd(x.v, y.a, c.a), _mm512_fnmadd_pd(x.v, y.b, c.b)}; }
inline Cv bcast(const double* p) { return {_mm512_broadcast_f64x4(_mm256_load_pd(p))}; }
template <int r>
inline Tv pick(Tv t) {
  return {_mm512_permutex_pd(t.a, r * 0x55), _mm512_permutex_pd(t.b, r * 0x55)};
}
inline Tv ttrans(Tv t) {
  return {_mm512_permutex2var_pd(t.a, _mm512_setr_epi64(0, 4, 8, 12, 1, 5, 9, 13), t.b),
          _mm512_permutex2var_pd(t.a, _mm512_setr_epi64(2, 6, 10, 14, 3, 7, 11, 15), t.b)};
}
inline __m512 tofloat(const double* p) {
  return _mm512_castpd_ps(
      _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_castps_pd(_mm512_cvtpd_ps(_mm512_load_pd(p)))),
                         _mm256_castps_pd(_mm512_cvtpd_ps(_mm512_load_pd(p + 8))), 1));
}
inline void put_tile(float* d, const double* s) { _mm512_store_ps(d, tofloat(s)); }
inline void stream_tile(float* d, const double* s) { _mm512_stream_ps(d, tofloat(s)); }
constexpr int KR = 4, KC = 2;  // tiles per microkernel
#else
struct Tv {
  __m256d a, b, c, d;
};
struct Cv {
  __m256d v;
};
inline Tv tload(const double* p) {
  return {_mm256_load_pd(p), _mm256_load_pd(p + 4), _mm256_load_pd(p + 8), _mm256_load_pd(p + 12)};
}
inline Tv tzero() {
  const __m256d z = _mm256_setzero_pd();
  return {z, z, z, z};
}
inline void tstore(double* p, Tv t) {
  _mm256_store_pd(p, t.a);
  _mm256_store_pd(p + 4, t.b);
  _mm256_store_pd(p + 8, t.c);
  _mm256_store_pd(p + 12, t.d);
}
inline Tv tadd(Tv x, Tv y) {
  return {_mm256_add_pd(x.a, y.a), _mm256_add_pd(x.b, y.b), _mm256_add_pd(x.c, y.c), _mm256_add_pd(x.d, y.d)};
}
inline Tv tmul(Cv x, Tv y) {
  return {_mm256_mul_pd(x.v, y.a), _mm256_mul_pd(x.v, y.b), _mm256_mul_pd(x.v, y.c), _mm256_mul_pd(x.v, y.d)};
}
inline Tv tfma(Cv x, Tv y, Tv c) {
  return {_mm256_fmadd_pd(x.v, y.a, c.a), _mm256_fmadd_pd(x.v, y.b, c.b), _mm256_fmadd_pd(x.v, y.c, c.c),
          _mm256_fmadd_pd(x.v, y.d, c.d)};
}
inline Tv tfnma(Cv x, Tv y, Tv c) {
  return {_mm256_fnmadd_pd(x.v, y.a, c.a), _mm256_fnmadd_pd(x.v, y.b, c.b), _mm256_fnmadd_pd(x.v, y.c, c.c),
          _mm256_fnmadd_pd(x.v, y.d, c.d)};
}
inline Cv bcast(const double* p) { return {_mm256_load_pd(p)}; }
template <int r>
inline Tv pick(Tv t) {
  return {_mm256_permute4x64_pd(t.a, r * 0x55), _mm256_permute4x64_pd(t.b, r * 0x55),
          _mm256_permute4x64_pd(t.c, r * 0x55), _mm256_permute4x64_pd(t.d, r * 0x55)};
}
inline Tv ttrans(Tv t) {
  const __m256d p = _mm256_unpacklo_pd(t.a, t.b), q = _mm256_unpackhi_pd(t.a, t.b), r = _mm256_unpacklo_pd(t.c, t.d),
                s = _mm256_unpackhi_pd(t.c, t.d);
  return {_mm256_permute2f128_pd(p, r, 0x20), _mm256_permute2f128_pd(q, s, 0x20), _mm256_permute2f128_pd(p, r, 0x31),
          _mm256_permute2f128_pd(q, s, 0x31)};
}
inline __m256 tofloat(const double* p) {
  return _mm256_set_m128(_mm256_cvtpd_ps(_mm256_load_pd(p + 4)), _mm256_cvtpd_ps(_mm256_load_pd(p)));
}
inline void put_tile(float* d, const double* s) {
  _mm256_store_ps(d, tofloat(s));
  _mm256_store_ps(d + 8, tofloat(s + 8));
}
inline void stream_tile(float* d, const double* s) {
  _mm256_stream_ps(d, tofloat(s));
  _mm256_stream_ps(d + 8, tofloat(s + 8));
}
constexpr int KR = 2, KC = 1;
#endif

// C[i][j] -= sum_p L[i][p] W[j][p]' for NR x NC tiles; U holds the tiles W[j][p]'.
template <int NR, int NC, bool ZERO = false>
inline __attribute__((always_inline)) void gemm(double* const* c, const double* l, ptrdiff_t ls, const double* u,
                                                ptrdiff_t us, int np) {
  Tv a[NR][NC];
#pragma GCC unroll 8
  for (int i = 0; i < NR; ++i)
#pragma GCC unroll 8
    for (int j = 0; j < NC; ++j) a[i][j] = ZERO ? tzero() : tload(c[i] + j * T);
  for (int p = 0; p < np; ++p, l += T, u += T) {
    Tv x[NC];
#pragma GCC unroll 8
    for (int j = 0; j < NC; ++j) x[j] = tload(u + j * us);
    auto column = [&]<int r>() __attribute__((always_inline)) {
      Tv b[NC];
#pragma GCC unroll 8
      for (int j = 0; j < NC; ++j) b[j] = pick<r>(x[j]);
#pragma GCC unroll 8
      for (int i = 0; i < NR; ++i) {
        const Cv q = bcast(l + i * ls + 4 * r);
#pragma GCC unroll 8
        for (int j = 0; j < NC; ++j) a[i][j] = tfnma(q, b[j], a[i][j]);
      }
    };
    column.template operator()<0>();
    column.template operator()<1>();
    column.template operator()<2>();
    column.template operator()<3>();
  }
#pragma GCC unroll 8
  for (int i = 0; i < NR; ++i)
#pragma GCC unroll 8
    for (int j = 0; j < NC; ++j) tstore(c[i] + j * T, a[i][j]);
}
// one tile column, rows [i0, i1): c, l advance by stride cs, ls
inline void gemm_col(double* c, ptrdiff_t cs, const double* l, ptrdiff_t ls, const double* u, int n, int np) {
  int i = 0;
  for (; i + KR <= n; i += KR, c += KR * cs, l += KR * ls) {
    double* cc[KR];
    for (int q = 0; q < KR; ++q) cc[q] = c + q * cs;
    gemm<KR, 1>(cc, l, ls, u, 0, np);
  }
  for (; i < n; ++i, c += cs, l += ls) gemm<1, 1>(&c, l, ls, u, 0, np);
}
// F[i][k] for the n rows from f, columns k in [k0, k1): subtract sum_{p < k0} F[i][p] W[k][p]'
inline void gemm_block(double* f, const double* u, ptrdiff_t st, int n, int k0, int k1) {
  if (k0 == 0) return;
  int i = 0;
  auto run = [&]<int NR>() {
    double* c[NR];
    int k = k0;
    for (; k + KC <= k1; k += KC) {
      for (int q = 0; q < NR; ++q) c[q] = f + q * st + (ptrdiff_t)k * T;
      gemm<NR, KC>(c, f, st, u + k * st, st, k0);
    }
    for (; k < k1; ++k) {
      for (int q = 0; q < NR; ++q) c[q] = f + q * st + (ptrdiff_t)k * T;
      gemm<NR, 1>(c, f, st, u + k * st, st, k0);
    }
  };
  for (; i + KR <= n; i += KR, f += KR * st) run.template operator()<KR>();
  for (; i < n; ++i, f += st) run.template operator()<1>();
}
// packed lower triangle C[a][b] = -L U, a in [a0, a1)
inline void syrk(double* C, const double* L, const double* U, int w, int a0, int a1) {
  auto row = [&](int a) { return C + ((ptrdiff_t)a * (a + 1) / 2) * T; };
  const ptrdiff_t st = (ptrdiff_t)w * T;
  int a = a0;
  for (; a + KR <= a1; a += KR) {
    double* c[KR];
    for (int q = 0; q < KR; ++q) c[q] = row(a + q);
    const double* l = L + a * st;
    int b = 0;
    for (; b + KC <= a + 1; b += KC) {
      double* d[KR];
      for (int q = 0; q < KR; ++q) d[q] = c[q] + (ptrdiff_t)b * T;
      gemm<KR, KC, true>(d, l, st, U + b * st, st, w);
    }
    for (; b < a + KR; ++b)
      for (int q = std::max(0, b - a); q < KR; ++q) {
        double* d = c[q] + (ptrdiff_t)b * T;
        gemm<1, 1, true>(&d, l + q * st, st, U + b * st, st, w);
      }
  }
  for (; a < a1; ++a)
    for (int b = 0; b <= a; ++b) {
      double* d = row(a) + (ptrdiff_t)b * T;
      gemm<1, 1, true>(&d, L + a * st, st, U + b * st, st, w);
    }
}
// on entry f = W; on exit f = W S (S symmetric) and u = W'
inline void scale_tile(double* f, double* u, Tv s0, Tv s1, Tv s2, Tv s3) {
  const Tv x = tfma(bcast(f + 12), s3, tfma(bcast(f + 8), s2, tfma(bcast(f + 4), s1, tmul(bcast(f), s0))));
  tstore(u, ttrans(tload(f)));
  tstore(f, x);
}
inline void add_tile(double* d, const double* s) { tstore(d, tadd(tload(d), tload(s))); }

// Inverse of a symmetric 4x4 (lower part of a used) by Bunch-Parlett LDL' with
// complete pivoting. Returns number of negative eigenvalues; tiny pivots are
// perturbed and counted in nfix.
inline int inv_sym4(const double* a, double* inv, double eps, int& nfix) {
  double m[4][4];
  for (int j = 0; j < 4; ++j)
    for (int i = j; i < 4; ++i) m[i][j] = m[j][i] = a[i + 4 * j];
  int pv[4] = {0, 1, 2, 3};
  double L[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
  double di[4] = {0, 0, 0, 0}, off[4] = {0, 0, 0, 0};  // inverse of D blocks
  bool two[4] = {false, false, false, false};
  int neg = 0;
  auto swp = [&](int p, int q, int k) {
    if (p == q) return;
    for (int c = 0; c < 4; ++c) std::swap(m[p][c], m[q][c]);
    for (int c = 0; c < 4; ++c) std::swap(m[c][p], m[c][q]);
    for (int c = 0; c < k; ++c) std::swap(L[p][c], L[q][c]);
    std::swap(pv[p], pv[q]);
  };
  int k = 0;
  while (k < 4) {
    double d1 = -1, o1 = -1;
    int id = k, r = k, s = k;
    for (int i = k; i < 4; ++i) {
      if (std::fabs(m[i][i]) > d1) {
        d1 = std::fabs(m[i][i]);
        id = i;
      }
      for (int j = k; j < i; ++j)
        if (std::fabs(m[i][j]) > o1) {
          o1 = std::fabs(m[i][j]);
          r = i;
          s = j;
        }
    }
    if (k == 3 || d1 >= 0.6403882032022076 * o1) {
      swp(k, id, k);
      double d = m[k][k];
      const double lim = eps;  // absolute: active bounds make anorm huge, that is benign
      if (!(std::fabs(d) > lim)) {
        d = d < 0 ? -std::max(lim, 1e-20) : std::max(lim, 1e-20);
        ++nfix;
      }
      if (d < 0) ++neg;
      di[k] = 1.0 / d;
      for (int i = k + 1; i < 4; ++i) L[i][k] = m[i][k] * di[k];
      for (int i = k + 1; i < 4; ++i)
        for (int j = k + 1; j < 4; ++j) m[i][j] -= L[i][k] * m[k][j];
      ++k;
    } else {
      swp(k, s, k);
      if (r == k) r = s;
      swp(k + 1, r, k);
      const double p = m[k][k], q = m[k + 1][k], t = m[k + 1][k + 1], det = p * t - q * q;
      const double idet = 1.0 / det;  // det < 0 for a Bunch-Parlett 2x2 pivot
      ++neg;
      two[k] = true;
      di[k] = t * idet;
      di[k + 1] = p * idet;
      off[k] = -q * idet;
      double l0[4], l1[4];
      for (int i = k + 2; i < 4; ++i) {
        l0[i] = m[i][k] * di[k] + m[i][k + 1] * off[k];
        l1[i] = m[i][k] * off[k] + m[i][k + 1] * di[k + 1];
      }
      for (int i = k + 2; i < 4; ++i)
        for (int j = k + 2; j < 4; ++j) m[i][j] -= l0[i] * m[k][j] + l1[i] * m[k + 1][j];
      for (int i = k + 2; i < 4; ++i) {
        L[i][k] = l0[i];
        L[i][k + 1] = l1[i];
      }
      k += 2;
    }
  }
  // inv = P' L^-T D^-1 L^-1 P : compute M = L^-1 (unit lower), then M' D^-1 M
  double M[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
  for (int i = 1; i < 4; ++i)
    for (int j = 0; j < i; ++j) {
      double x = 0;
      for (int c = j; c < i; ++c) x -= L[i][c] * M[c][j];
      M[i][j] = x;
    }
  double DM[4][4];
  for (int c = 0; c < 4; ++c)
    for (int i = 0; i < 4;) {
      if (two[i]) {
        DM[i][c] = di[i] * M[i][c] + off[i] * M[i + 1][c];
        DM[i + 1][c] = off[i] * M[i][c] + di[i + 1] * M[i + 1][c];
        i += 2;
      } else {
        DM[i][c] = di[i] * M[i][c];
        ++i;
      }
    }
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j <= i; ++j) {
      double x = 0;
      for (int c = i; c < 4; ++c) x += M[c][i] * DM[c][j];
      inv[pv[i] + 4 * pv[j]] = inv[pv[j] + 4 * pv[i]] = x;
    }
  return neg;
}

// The same, faster: block elimination of (0,1) then (2,3). If that would lose more than about
// three digits, pivot properly.
inline int inv_tile(const double* a, double* inv, double eps, int& nfix) {
  const double a00 = a[0], a10 = a[1], a11 = a[5], b00 = a[2], b10 = a[3], b01 = a[6], b11 = a[7], c00 = a[10],
               c10 = a[11], c11 = a[15];
  const double p = a00 * a11, q = a10 * a10, det = p - q;
  if (std::fabs(det) > 1e-3 * (std::fabs(p) + q)) {
    const double id = 1 / det, x00 = a11 * id, x10 = -a10 * id, x11 = a00 * id;  // A^-1
    const double y00 = b00 * x00 + b01 * x10, y01 = b00 * x10 + b01 * x11;       // Y = B A^-1
    const double y10 = b10 * x00 + b11 * x10, y11 = b10 * x10 + b11 * x11;
    const double s00 = c00 - (y00 * b00 + y01 * b01), s10 = c10 - (y10 * b00 + y11 * b01),
                 s11 = c11 - (y10 * b10 + y11 * b11);
    const double ps = s00 * s11, qs = s10 * s10, ds = ps - qs;
    if (std::fabs(ds) > 1e-3 * (std::fabs(ps) + qs)) {
      const double is = 1 / ds, t00 = s11 * is, t10 = -s10 * is, t11 = s00 * is;  // S^-1
      const double z00 = t00 * y00 + t10 * y10, z01 = t00 * y01 + t10 * y11, z10 = t10 * y00 + t11 * y10,
                   z11 = t10 * y01 + t11 * y11;
      const double u00 = y00 * z00 + y10 * z10, u10 = y01 * z00 + y11 * z10, u11 = y01 * z01 + y11 * z11;
      const double r00 = x00 + u00, r10 = x10 + u10, r11 = x11 + u11;
      const double big = 1e6 * std::max({std::fabs(z00), std::fabs(z01), std::fabs(z10), std::fabs(z11)});
      if ((std::fabs(r00) > 1e-3 * std::fabs(x00) || std::fabs(x00) < big) &&
          (std::fabs(r11) > 1e-3 * std::fabs(x11) || std::fabs(x11) < big) && std::fabs(id) < 1e30 &&
          std::fabs(is) < 1e30) {
        inv[0] = r00;
        inv[1] = inv[4] = r10;
        inv[5] = r11;
        inv[2] = inv[8] = -z00;
        inv[6] = inv[9] = -z01;
        inv[3] = inv[12] = -z10;
        inv[7] = inv[13] = -z11;
        inv[10] = t00;
        inv[11] = inv[14] = t10;
        inv[15] = t11;
        return (det < 0 ? 1 : a00 < 0 ? 2 : 0) + (ds < 0 ? 1 : s00 < 0 ? 2 : 0);
      }
    }
  }
  return inv_sym4(a, inv, eps, nfix);
}

#ifndef PIVOT
#define PIVOT inv_tile
#endif
// ------------------------------------------------------------------ solver --
class Solver {
 public:
  int n = 0, ns = 0, ne = 0;
  std::vector<int> perm, iperm;     // perm[new] = old
  std::vector<int> sc;              // supernode column starts
  std::vector<int64_t> rp;          // row-list pointers
  std::vector<int> rows;            // below-diagonal rows (new numbering)
  std::vector<int64_t> lp;          // tile offset of each L panel
  std::vector<int> spar, sno;       // supernode parent / node->supernode
  std::vector<int> rel;             // child's row -> local index in parent front
  std::vector<int> chp, ch;         // children lists
  std::vector<int64_t> epos, dpos;  // tile position of each edge / diagonal
  std::vector<int64_t> flops_s;
  int64_t ltiles = 0, flops = 0;
  int maxfront = 0;

  AlignedBuf<float> Lf;   // finished factor without the unused half of the diagonal blocks,
  AlignedBuf<double> Ld;  // in one of the two precisions
  bool single = false;
  int64_t dmax = 20 << 20;  // largest factor in bytes kept in double precision
  template <class R>
  R* lptr(int s) const {
    if constexpr (sizeof(R) == 4)
      return Lf.p + lq[s] * T;
    else
      return Ld.p + lq[s] * T;
  }
  std::vector<int64_t> lq;                // tile offset of each supernode in L
  AlignedBuf<double> Dinv, Ltop;          // Ltop: working panels of the top fronts
  std::vector<AlignedBuf<double>> panel;  // per thread: working panel of the current subtree front
  std::vector<int64_t> ptop;              // offset in Ltop, or -1
  int neg = 0, nfix = 0;
  // Pivot tiles (th, v, lp, lq) with a number of negative eigenvalues other than two. In
  // [H J'; J -D] with D > 0 the multipliers give each tile two; one more means that the 2x2 Schur
  // complement of (th, v) has an eigenvalue e < 0, with eigenvector u.
  struct Odd {
    int bus, extra;
    double e, u0, u1;
  };
  std::vector<Odd> odd;
  std::mutex odd_lock;
  // Of the tiles in `odd`, those whose surplus is not made up for further up the tree.
  std::vector<Odd> culprits() {
    std::sort(odd.begin(), odd.end(), [](const Odd& a, const Odd& b) { return a.bus < b.bus; });
    const int ns = (int)sc.size() - 1;
    std::vector<int> fd(ns), sn;
    for (int s = 0; s < ns; ++s) {
      fd[s] = sc[s];
      for (int q = chp[s]; q < chp[s + 1]; ++q) fd[s] = std::min(fd[s], fd[ch[q]]);
    }
    std::vector<Odd> st;
    for (const Odd& o : odd) {
      if (o.extra > 0) {
        st.push_back(o);
        continue;
      }
      const int s = (int)(std::upper_bound(sc.begin(), sc.end(), o.bus) - sc.begin()) - 1;
      int left = -o.extra;
      for (int k = (int)st.size() - 1; k >= 0 && left > 0 && st[k].bus >= fd[s]; --k) {
        const int m = std::min(left, st[k].extra);
        st[k].extra -= m;
        left -= m;
      }
      st.erase(std::remove_if(st.begin(), st.end(), [](const Odd& a) { return a.extra == 0; }), st.end());
    }
    return st;
  }
  // direction d with d' K d = o.e, nonzero only in the subtree below the tile
  void curvature(const Odd& o, double* x) const {
    std::memset(x, 0, 4 * sizeof(double) * (size_t)sc.back());
    x[4 * (size_t)o.bus] = o.e * o.u0;
    x[4 * (size_t)o.bus + 1] = o.e * o.u1;
    if (single)
      solve_t<float, false>(x);
    else
      solve_t<double, false>(x);
  }
  bool stream = false;  // factor larger than the cache: write it past the cache

  // parallel schedule
  int nth = 1;
  mutable Pool pool;
  mutable SpinBarrier bar;
  OwnerQueue queue_f;
  mutable OwnerQueue queue_s, queue_b;
  std::vector<int> task_part;  // tasks of thread t: [task_part[t], task_part[t+1])
  std::vector<int> level_par;  // end of the fronts in each level that all threads share
  std::vector<AlignedBuf<double>> work;
  std::vector<int> task_first, task_root;    // subtree tasks (postorder ranges)
  std::vector<int> top;                      // supernodes above the subtrees
  std::vector<int> level_ptr;                // levels of `top`
  std::vector<AlignedBuf<double>> stackbuf;  // one CB stack per subtree task
  AlignedBuf<double> topcb;
  std::vector<double*> cb;  // where each supernode's CB lives
  std::vector<int64_t> topoff;

  static int64_t tri(int64_t m) { return m * (m + 1) / 2; }

  // edges (a[e], b[e]) must be unique unordered pairs in the ORIGINAL numbering.
  void analyze(int n_, const std::vector<int>& ea, const std::vector<int>& eb, int nthreads) {
    n = n_;
    ne = (int)ea.size();
    nth = nthreads;
    pool.n = nthreads;
    std::vector<int> xadj(n + 1, 0), adj(2 * (size_t)ne);
    for (int e = 0; e < ne; ++e) {
      ++xadj[ea[e] + 1];
      ++xadj[eb[e] + 1];
    }
    for (int i = 0; i < n; ++i) xadj[i + 1] += xadj[i];
    {
      std::vector<int> f(xadj.begin(), xadj.end() - 1);
      for (int e = 0; e < ne; ++e) {
        adj[f[ea[e]]++] = eb[e];
        adj[f[eb[e]]++] = ea[e];
      }
    }
    Ordering o = order_nodes(n, xadj, adj, 1);

    std::vector<int> pos(n);
    for (int k = 0; k < n; ++k) pos[o.perm[k]] = k;
    std::vector<int> par(n, -1), cnt(n);
    for (int k = 0; k < n; ++k) {
      int m = n;
      const int v = o.perm[k], *a = o.list.data() + o.beg[v];
      for (int q = 0; q < o.len[v]; ++q) m = std::min(m, pos[a[q]]);
      par[k] = m == n ? -1 : m;
      cnt[k] = o.len[v];
    }
    // postorder; the child with the largest count goes last so that chains merge
    std::vector<std::vector<int>> kids(n);
    std::vector<int> roots;
    for (int k = 0; k < n; ++k) (par[k] < 0 ? roots : kids[par[k]]).push_back(k);
    std::vector<int> post;
    post.reserve(n);
    std::vector<std::pair<int, size_t>> st;
    for (int k = 0; k < n; ++k)
      std::sort(kids[k].begin(), kids[k].end(), [&](int x, int y) { return cnt[x] < cnt[y]; });
    for (int r : roots) {
      st.push_back({r, 0});
      while (!st.empty()) {
        auto& [v, i] = st.back();
        if (i < kids[v].size()) {
          int c = kids[v][i++];
          st.push_back({c, 0});
        } else {
          post.push_back(v);
          st.pop_back();
        }
      }
    }
    std::vector<int> np(n);
    for (int k = 0; k < n; ++k) np[post[k]] = k;
    perm.resize(n);
    iperm.resize(n);
    std::vector<int> par2(n), cnt2(n);
    for (int k = 0; k < n; ++k) {
      perm[np[k]] = o.perm[k];
      par2[np[k]] = par[k] < 0 ? -1 : np[par[k]];
      cnt2[np[k]] = cnt[k];
    }
    for (int k = 0; k < n; ++k) iperm[perm[k]] = k;

    // supernodes: fundamental chains, then relaxed merging of a last child
    std::vector<int> sfirst;
    std::vector<int64_t> zeros;
    std::vector<int> nkid(n, 0);
    for (int k = 0; k < n; ++k)
      if (par2[k] >= 0) ++nkid[par2[k]];
    sc.clear();
    std::vector<int> slen, sm;  // width, rows below
    std::vector<int64_t> sz;    // explicit zeros
    for (int k = 0; k < n; ++k) {
      slen.push_back(1);
      sm.push_back(cnt2[k]);
      sz.push_back(0);
      sfirst.push_back(k);
      while (sfirst.size() > 1) {
        const int s = (int)sfirst.size() - 1, c = s - 1;
        if (par2[sfirst[s] - 1] < sfirst[s] || par2[sfirst[s] - 1] > sfirst[s] + slen[s] - 1) break;
        // only merge when the parent of the child's last column is s's first column
        if (par2[sfirst[s] - 1] != sfirst[s]) break;
        const int64_t w1 = slen[c], m1 = sm[c], w2 = slen[s], m2 = sm[s];
        const int64_t z = sz[c] + sz[s] + w1 * (w2 + m2 - m1);
        const int64_t tot = tri(w1 + w2) + (w1 + w2) * m2;
        const int64_t w = w1 + w2;
        const double fz = double(z) / double(tot);
        const bool ok =
            z == 0 || (w <= 4 && fz < 0.35) || (w <= 12 && fz < 0.15) || (w <= 32 && fz < 0.08) || fz < 0.03;
        if (!ok) break;
        slen[c] = (int)w;
        sm[c] = (int)m2;
        sz[c] = z;
        slen.pop_back();
        sm.pop_back();
        sz.pop_back();
        sfirst.pop_back();
        break;
      }
    }
    ns = (int)sfirst.size();
    sc = sfirst;
    sc.push_back(n);
    sno.resize(n);
    for (int s = 0; s < ns; ++s)
      for (int k = sc[s]; k < sc[s + 1]; ++k) sno[k] = s;
    spar.assign(ns, -1);
    rp.assign(ns + 1, 0);
    rows.clear();
    for (int s = 0; s < ns; ++s) {
      const int last = sc[s + 1] - 1;
      const size_t b = rows.size();
      {
        const int v = perm[last], *a = o.list.data() + o.beg[v];
        for (int q = 0; q < o.len[v]; ++q) rows.push_back(iperm[a[q]]);
      }
      std::sort(rows.begin() + b, rows.end());
      rp[s + 1] = (int64_t)rows.size();
      if (rows.size() > b) spar[s] = sno[rows[b]];
    }
    lp.assign(ns + 1, 0);
    flops_s.assign(ns, 0);
    flops = 0;
    maxfront = 0;
    for (int s = 0; s < ns; ++s) {
      const int64_t w = sc[s + 1] - sc[s], m = rp[s + 1] - rp[s];
      lp[s + 1] = lp[s] + w * (w + m);
      maxfront = std::max(maxfront, (int)(w + m));
      int64_t f = 0;
      for (int64_t k = 0; k < w; ++k) f += (w - k + m) * (w - k + m);
      flops_s[s] = f * 64 + 400;  // + small constant for overhead
      flops += f * 64;
    }
    ltiles = lp[ns];
    // relative indices
    rel.resize(rows.size());
    for (int s = 0; s < ns; ++s) {
      const int p = spar[s];
      if (p < 0) continue;
      const int w = sc[p + 1] - sc[p];
      int64_t q = rp[p];
      for (int64_t i = rp[s]; i < rp[s + 1]; ++i) {
        const int r = rows[i];
        if (r < sc[p + 1])
          rel[i] = r - sc[p];
        else {
          while (rows[q] != r) ++q;
          rel[i] = w + (int)(q - rp[p]);
        }
      }
    }
    chp.assign(ns + 1, 0);
    for (int s = 0; s < ns; ++s)
      if (spar[s] >= 0) ++chp[spar[s] + 1];
    for (int s = 0; s < ns; ++s) chp[s + 1] += chp[s];
    ch.resize(chp[ns]);
    {
      std::vector<int> f(chp.begin(), chp.end() - 1);
      for (int s = 0; s < ns; ++s)
        if (spar[s] >= 0) ch[f[spar[s]]++] = s;
    }
    // positions
    dpos.resize(n);
    epos.resize(ne);
    for (int k = 0; k < n; ++k) {
      const int s = sno[k], w = sc[s + 1] - sc[s], j = k - sc[s];
      dpos[k] = lp[s] + (int64_t)j * w + j;
    }
    for (int e = 0; e < ne; ++e) {
      const int a = iperm[ea[e]], b = iperm[eb[e]], c = std::min(a, b), r = std::max(a, b);
      const int s = sno[c], w = sc[s + 1] - sc[s], j = c - sc[s];
      int64_t i;
      if (r < sc[s + 1])
        i = r - sc[s];
      else
        i = w + (std::lower_bound(rows.begin() + rp[s], rows.begin() + rp[s + 1], r) - (rows.begin() + rp[s]));
      epos[e] = lp[s] + i * w + j;
    }
    lq.assign(ns + 1, 0);
    for (int s = 0; s < ns; ++s) {
      const int64_t w = sc[s + 1] - sc[s];
      lq[s + 1] = lq[s] + w * (w - 1) / 2 + w * (rp[s + 1] - rp[s]);
    }
    single = lq[ns] * T * (int64_t)sizeof(double) > dmax;
    stream = single && lq[ns] * T * (int64_t)sizeof(float) > (int64_t)24 << 20;
    if (single)
      Lf.resize((size_t)lq[ns] * T);
    else
      Ld.resize((size_t)lq[ns] * T);
    Dinv.resize((size_t)n * T);
  }

  // K given as diagonal tiles Kd (new numbering) and edge tiles Ke, where the
  // tile of edge e has row = later-eliminated endpoint, col = earlier one.
  void factor(const double* Kd, const double* Ke, double reg = 0) {
    K_d = Kd;
    K_e = Ke;
    K_reg = reg;
    odd.clear();
    queue_f.reset(task_part);
    std::atomic<int> aneg{0}, afix{0};
    for (auto& c : level_next) c.v.store(0, std::memory_order_relaxed);
    auto job = [&](int me) {
      const int np = nth;
      int tneg = 0, tfix = 0;
      double* W = work[me].p;
      for (int t; (t = queue_f.pop(me, np)) >= 0;) {
        double* sp = stackbuf[t].p;
        for (int s = task_first[t]; s <= task_root[t]; ++s) {
          const int64_t m = rp[s + 1] - rp[s];
          // children CBs sit on top of the stack; build ours above, then slide down
          double* base = sp;
          if (chp[s + 1] > chp[s]) base = cb[ch[chp[s]]];
          double* mine = s == task_root[t] ? topcb.p + topoff[s] : sp;
          front(s, panel[me].p, mine, W, tneg, tfix);
          if (s != task_root[t]) {
            if (base != sp && m > 0) std::memmove(base, sp, (size_t)tri(m) * T * sizeof(double));
            cb[s] = base;
            sp = base + tri(m) * T;
          } else
            cb[s] = mine;
        }
      }
      bar.wait(np);
      for (size_t l = 0; l + 1 < level_ptr.size(); ++l) {
        for (int i = level_ptr[l]; i < level_par[l]; ++i) {  // dominant fronts: all threads on each
          const int s = top[i];
          if (me == 0) cb[s] = topcb.p + topoff[s];
          front_par(s, topcb.p + topoff[s], work[0].p, me, np, tneg, tfix);
        }
        for (int i; (i = level_par[l] + level_next[l].v.fetch_add(1, std::memory_order_relaxed)) < level_ptr[l + 1];) {
          const int s = top[i];
          cb[s] = topcb.p + topoff[s];
          front(s, Ltop.p + ptop[s] * T, cb[s], W, tneg, tfix);
        }
        if (level_ptr[l + 1] > level_par[l]) bar.wait(np);
      }
      aneg += tneg;
      afix += tfix;
    };
    pool.run(job);
    neg = aneg;
    nfix = afix;
  }

  // x: 4 doubles per node, new numbering, solved in place. Subtree tasks run in parallel;
  // their updates to ancestors go to a buffer per task and are added before the top part.
  // With cv: solve with the low-rank correction below; cv holds v on entry and c on return.
  void solve(double* x, double* cv = nullptr) const {
    if (single)
      solve_t<float>(x, cv);
    else
      solve_t<double>(x, cv);
  }

  // ---- exact low-rank correction
  // Let M = L D L' be the factored matrix and V a few sparse columns. The bordered matrix
  // [M - V V', V; V', -E] with 0 < E < 1 diagonal is wanted instead of the one with E = 1, which
  // M alone solves. By the Woodbury formula it needs c = H^-1 (V' M^-1 u - v), where
  // H = V' M^-1 V + E / (1 - E), and the solution of M alone with v replaced by v - c. With
  // Y = L^-1 V both steps fit between the forward and the backward pass. Y is nonzero only on the
  // paths from the columns' buses to the root and is kept by supernode.
  struct Entry {
    int dof;
    double x;
  };
  struct LowRank {
    int k = 0, neg = 0;                                  // columns; negative eigenvalues of H
    std::vector<double> sg, H0;                          // signs of the pivots of H = L sg L'
    std::vector<int> sn, ptr, col;                       // supernodes touched; the columns nonzero in each
    std::vector<size_t> off;                             // blocks of (columns there) x (4 width) numbers
    std::vector<double> Y, Z, H;                         // Z = D^-1 Y; H holds its Cholesky factor
    std::vector<std::vector<std::pair<int, int>>> path;  // per column: (index into sn, position there)
    mutable std::vector<double> g;
    std::vector<std::vector<int>> way;
  } lr;
  std::vector<int> lr_mark;
  std::vector<AlignedBuf<double>> lr_x;
  // ent holds 4 entries per column, ed the diagonal of E / (1 - E)
  bool low_rank(int k, const std::vector<Entry>& ent, const std::vector<double>& ed) {
    lr.k = lr.neg = 0;
    if (k == 0) return true;
    lr_mark.assign(ns, -1);
    lr.sn.clear();
    lr.path.resize(k);
    // a path is the merge of the two walks to the root; both ascend, and so does the result
    auto& way = lr.way;
    if ((int)way.size() < k) way.resize(k);
    for (int j = 0; j < k; ++j) {
      way[j].clear();
      int a = sno[ent[4 * j].dof / 4], b = sno[ent[4 * j + 2].dof / 4];
      while (a >= 0 || b >= 0) {
        const int q = b < 0 || (a >= 0 && a < b) ? a : b;
        if (a == q) a = spar[a];
        if (b == q) b = spar[b];
        way[j].push_back(q);
        if (lr_mark[q] < 0) {
          lr_mark[q] = 0;
          lr.sn.push_back(q);
        }
      }
    }
    std::sort(lr.sn.begin(), lr.sn.end());
    const int m = (int)lr.sn.size();
    for (int i = 0; i < m; ++i) lr_mark[lr.sn[i]] = i;
    lr.ptr.assign(m + 1, 0);
    for (int j = 0; j < k; ++j)
      for (int q : way[j]) ++lr.ptr[lr_mark[q] + 1];
    lr.off.assign(m + 1, 0);
    for (int i = 0; i < m; ++i) {
      lr.off[i + 1] = lr.off[i] + (size_t)lr.ptr[i + 1] * 4 * (sc[lr.sn[i] + 1] - sc[lr.sn[i]]);
      lr.ptr[i + 1] += lr.ptr[i];
    }
    lr.col.resize(lr.ptr[m]);
    {
      std::vector<int> f(lr.ptr.begin(), lr.ptr.end() - 1);
      for (int j = 0; j < k; ++j) {
        lr.path[j].clear();
        for (int q : way[j]) {
          const int i = lr_mark[q];
          lr.path[j].push_back({i, f[i] - lr.ptr[i]});
          lr.col[f[i]++] = j;
        }
      }
    }
    if (lr.Y.size() < lr.off[m]) {
      lr.Y.resize(lr.off[m] + lr.off[m] / 2);
      lr.Z.resize(lr.Y.size());
    }
    lr.H.assign((size_t)k * k, 0.0);
    lr.g.resize((size_t)nth * (k + 8));
    if ((int)lr_x.size() < nth) lr_x.resize(nth);
    std::atomic<int> n1{0}, n2{0};
    auto job = [&](int me) {
      auto& W = lr_x[me];
      if (W.n < 4 * (size_t)n) {
        W.resize(4 * (size_t)n);
        std::memset(W.p, 0, 32 * (size_t)n);
      }
      for (int j; (j = n1.fetch_add(1)) < k;) {
        for (int e = 0; e < 4; ++e) W.p[ent[4 * j + e].dof] += ent[4 * j + e].x;
        for (auto [i, at] : lr.path[j]) {
          const int q = lr.sn[i], w = sc[q + 1] - sc[q];
          double* xs = W.p + 4 * (size_t)sc[q];
          if (single)
            sweep<float>(q, W.p);
          else
            sweep<double>(q, W.p);
          double *y = &lr.Y[lr.off[i] + (size_t)at * 4 * w], *z = &lr.Z[lr.off[i] + (size_t)at * 4 * w];
          std::memcpy(y, xs, 32 * (size_t)w);
          std::memset(xs, 0, 32 * (size_t)w);
          const double* d = Dinv.p + (size_t)sc[q] * T;
          for (int c = 0; c < w; ++c, d += T)
            for (int r = 0; r < 4; ++r)
              z[4 * c + r] =
                  d[r] * y[4 * c] + d[r + 4] * y[4 * c + 1] + d[r + 8] * y[4 * c + 2] + d[r + 12] * y[4 * c + 3];
        }
      }
      bar.wait(nth);
      for (int j; (j = n2.fetch_add(1)) < k;) {
        double* h = &lr.H[(size_t)j * k];
        for (auto [i, at] : lr.path[j]) {
          const int w = 4 * (sc[lr.sn[i] + 1] - sc[lr.sn[i]]);
          const double *z = &lr.Z[lr.off[i] + (size_t)at * w], *y = &lr.Y[lr.off[i]];
          for (int a = 0; a <= at; ++a, y += w) h[lr.col[lr.ptr[i] + a]] += dotp(z, y, w);
        }
        h[j] += ed[j];
      }
    };
    pool.run(job);
    // Cholesky by blocks of rows; the reciprocal of the diagonal is stored
    double* H = lr.H.data();
    const int NBK = 32;
    bool fine = true;
    auto update = [&](int j, int b, int e) {  // row j, columns [b, e), against the columns before b
      double* h = H + (size_t)j * k;
      for (int i = b; i < std::min(e, j + 1); ++i) h[i] -= dotp(h, H + (size_t)i * k, b);
    };
    auto solve_row = [&](int j, int b, int e) {
      double* h = H + (size_t)j * k;
      for (int i = b; i < std::min(e, j); ++i)
        h[i] = (h[i] - dotp(h + b, H + (size_t)i * k + b, i - b)) * H[(size_t)i * k + i];
    };
    auto chol = [&](int me, int np) {
      for (int b = 0; b < k; b += NBK) {
        const int e = std::min(b + NBK, k);
        for (int j = b + me; j < k; j += np) update(j, b, e);
        if (np > 1) bar.wait(np);
        if (me == 0)
          for (int j = b; j < e; ++j) {
            solve_row(j, b, e);
            double* h = H + (size_t)j * k;
            const double d0 = h[j], d = d0 - dotp(h + b, h + b, j - b);
            if (!(d > 1e-14 * d0)) {
              fine = false;
              h[j] = 0;
            } else
              h[j] = 1 / std::sqrt(d);
          }
        if (np > 1) bar.wait(np);
        for (int j = e + me; j < k; j += np) solve_row(j, b, e);
        if (np > 1) bar.wait(np);
      }
    };
    lr.H0 = lr.H;
    lr.sg.assign(k, 1.0);
    if (k < 48 || nth == 1)
      chol(0, 1);
    else {
      auto cj = [&](int me) { chol(me, nth); };
      pool.run(cj);
    }
    // indefinite: the same with signs. The bordered matrix then has lr.neg fewer negative eigenvalues than M
    if (!fine) {
      lr.H = lr.H0;
      H = lr.H.data();
      for (int j = 0; j < k; ++j) {
        double* h = H + (size_t)j * k;
        for (int i = 0; i < j; ++i) {
          const double* q = H + (size_t)i * k;
          double t = h[i];
          for (int r = 0; r < i; ++r) t -= h[r] * lr.sg[r] * q[r];
          h[i] = t * q[i] * lr.sg[i];
        }
        double d = h[j];
        for (int r = 0; r < j; ++r) d -= h[r] * h[r] * lr.sg[r];
        if (!(std::fabs(d) > 1e-10 * std::fabs(h[j]))) return false;
        if (d < 0) {
          lr.sg[j] = -1;
          ++lr.neg;
        }
        h[j] = 1 / std::sqrt(std::fabs(d));
      }
    }
    lr.k = k;
    return true;
  }
  static double dotp(const double* a, const double* b, int n) {
    double t = 0;
#pragma omp simd reduction(+ : t)
    for (int i = 0; i < n; ++i) t += a[i] * b[i];
    return t;
  }
  template <class R>
  void sweep(int s, double* x) const {  // one supernode of L^-1, updates written to x itself
    const int w = sc[s + 1] - sc[s], m = (int)(rp[s + 1] - rp[s]);
    alignas(64) double Xs[4 * T];
    double* X = w <= 4 ? Xs : xbig();
    const R* l = unit_lower<R>(lptr<R>(s), x + 4 * (size_t)sc[s], X, w);
    const int* r = rows.data() + rp[s];
    switch (w) {
      case 1:
        rows_sub<1>(l, X, w, x, r, m, nullptr, r, 0);
        break;
      case 2:
        rows_sub<2>(l, X, w, x, r, m, nullptr, r, 0);
        break;
      case 3:
        rows_sub<3>(l, X, w, x, r, m, nullptr, r, 0);
        break;
      default:
        rows_sub<0>(l, X, w, x, r, m, nullptr, r, 0);
    }
  }
  void lr_apply(int me, int np, double* x, double* v) const {  // between the passes
    const int m = (int)lr.sn.size(), k = lr.k, st = k + 8;
    double* g = &lr.g[(size_t)me * st];
    std::fill(g, g + k, 0.0);
    for (int i = me; i < m; i += np) {
      const int q = lr.sn[i], w = 4 * (sc[q + 1] - sc[q]);
      const double* z = &lr.Z[lr.off[i]];
      for (int a = lr.ptr[i]; a < lr.ptr[i + 1]; ++a, z += w) g[lr.col[a]] += dotp(z, x + 4 * (size_t)sc[q], w);
    }
    bar.wait(np);
    if (me == 0) {
      for (int j = 0; j < k; ++j) {
        double t = -v[j];
        for (int p = 0; p < np; ++p) t += lr.g[(size_t)p * st + j];
        v[j] = t;
      }
      for (int j = 0; j < k; ++j) v[j] = (v[j] - dotp(&lr.H[(size_t)j * k], v, j)) * lr.H[(size_t)j * k + j];
      if (lr.neg)
        for (int j = 0; j < k; ++j) v[j] *= lr.sg[j];
      for (int j = k - 1; j >= 0; --j) {
        v[j] *= lr.H[(size_t)j * k + j];
        const double* h = &lr.H[(size_t)j * k];
        for (int i = 0; i < j; ++i) v[i] -= h[i] * v[j];
      }
    }
    bar.wait(np);
    for (int i = me; i < m; i += np) {
      const int q = lr.sn[i], w = 4 * (sc[q + 1] - sc[q]);
      const double* y = &lr.Y[lr.off[i]];
      double* xs = x + 4 * (size_t)sc[q];
      for (int a = lr.ptr[i]; a < lr.ptr[i + 1]; ++a, y += w) {
        const double c = v[lr.col[a]];
        for (int r = 0; r < w; ++r) xs[r] -= c * y[r];
      }
    }
    bar.wait(np);
  }
  template <class R, bool FWD = true>
  void solve_t(double* x, double* cv = nullptr) const {
    queue_s.reset(task_part);
    queue_b.reset(task_part);
    auto job = [&](int me) {
      const int np = nth;
      if (FWD)
        for (int t; (t = queue_s.pop(me, np)) >= 0;) {
          double* buf = tbuf.p + tboff[t];
          std::memset(buf, 0, (size_t)(tboff[t + 1] - tboff[t]) * sizeof(double));
          for (int s = task_first[t]; s <= task_root[t]; ++s) forward<R>(s, x, buf);
        }
      bar.wait(np);
      // top part: one front per thread within a level, updates passed up in buffers
      const int nlev = (int)level_ptr.size() - 1;
      if (FWD)
        for (int l = 0; l < nlev; ++l) {
          for (int i = level_ptr[l] + me; i < level_ptr[l + 1]; i += np) forward_top<R>(top[i], x);
          if (level_ptr[l + 1] - level_ptr[l] > 1 || l + 1 == nlev || level_ptr[l + 2] - level_ptr[l + 1] > 1)
            bar.wait(np);
        }
      if (cv && lr.k) lr_apply(me, np, x, cv);
      for (int l = nlev - 1; l >= 0; --l) {
        for (int i = level_ptr[l] + me; i < level_ptr[l + 1]; i += np) backward<R>(top[i], x);
        if (level_ptr[l + 1] - level_ptr[l] > 1 || l == 0 || level_ptr[l] - level_ptr[l - 1] > 1) bar.wait(np);
      }
      for (int t; (t = queue_b.pop(me, np)) >= 0;)
        for (int s = task_root[t]; s >= task_first[t]; --s) backward<R>(s, x);
    };
    pool.run(job);
  }

 public:
  // must follow analyze(): final numbering of the edges, then the parallel schedule
  void reindex_edges(const std::vector<int64_t>& pos) {
    epos.assign(pos.begin(), pos.end());
    schedule();
  }

 private:
  int maxw_ = 1;
  std::vector<int> lrow,
      nin;  // row index inside the task (the first nin rows), position in the task root's rows after that
  std::vector<int64_t> tboff, sboff;  // update buffers: by task, by supernode (task roots and top part)
  mutable AlignedBuf<double> tbuf;

  // Half tiles (two columns) of L, widened to double, against a spread vector.
#ifdef __AVX512F__
  struct Dv {
    __m512d a, b;
  };
  static inline Dv lt(const float* l) {
    return {_mm512_cvtps_pd(_mm256_load_ps(l)), _mm512_cvtps_pd(_mm256_load_ps(l + 8))};
  }
  static inline Dv ld(const double* x) { return {_mm512_load_pd(x), _mm512_load_pd(x + 8)}; }
  static inline Dv lt(const double* l) { return ld(l); }
  static inline Dv both(const double* x) {
    const __m512d v = _mm512_broadcast_f64x4(_mm256_loadu_pd(x));
    return {v, v};
  }
  static inline Dv mul(Dv x, Dv y) { return {_mm512_mul_pd(x.a, y.a), _mm512_mul_pd(x.b, y.b)}; }
  static inline Dv fma(Dv x, Dv y, Dv c) { return {_mm512_fmadd_pd(x.a, y.a, c.a), _mm512_fmadd_pd(x.b, y.b, c.b)}; }
  static inline Dv zero() { return {_mm512_setzero_pd(), _mm512_setzero_pd()}; }
  static inline __m256d sumcols(Dv x) {
    const __m512d s_ = _mm512_add_pd(x.a, x.b);
    return _mm256_add_pd(_mm512_castpd512_pd256(s_), _mm512_extractf64x4_pd(s_, 1));
  }
  static inline __m256d sumrows(Dv x) {  // sum of each column
    const __m512d h =
        _mm512_add_pd(_mm512_unpacklo_pd(x.a, x.b), _mm512_unpackhi_pd(x.a, x.b));  // c0 c2 c0 c2 c1 c3 c1 c3
    const __m256d p = _mm512_castpd512_pd256(h), q = _mm512_extractf64x4_pd(h, 1);
    const __m128d u = _mm_add_pd(_mm256_castpd256_pd128(p), _mm256_extractf128_pd(p, 1)),
                  v = _mm_add_pd(_mm256_castpd256_pd128(q), _mm256_extractf128_pd(q, 1));
    return _mm256_set_m128d(_mm_unpackhi_pd(u, v), _mm_unpacklo_pd(u, v));
  }
#else
  struct Dv {
    __m256d a, b, c, d;
  };
  static inline Dv lt(const float* l) {
    return {_mm256_cvtps_pd(_mm_load_ps(l)), _mm256_cvtps_pd(_mm_load_ps(l + 4)), _mm256_cvtps_pd(_mm_load_ps(l + 8)),
            _mm256_cvtps_pd(_mm_load_ps(l + 12))};
  }
  static inline Dv ld(const double* x) {
    return {_mm256_load_pd(x), _mm256_load_pd(x + 4), _mm256_load_pd(x + 8), _mm256_load_pd(x + 12)};
  }
  static inline Dv lt(const double* l) { return ld(l); }
  static inline Dv both(const double* x) {
    const __m256d v = _mm256_loadu_pd(x);
    return {v, v, v, v};
  }
  static inline Dv mul(Dv x, Dv y) {
    return {_mm256_mul_pd(x.a, y.a), _mm256_mul_pd(x.b, y.b), _mm256_mul_pd(x.c, y.c), _mm256_mul_pd(x.d, y.d)};
  }
  static inline Dv fma(Dv x, Dv y, Dv c) {
    return {_mm256_fmadd_pd(x.a, y.a, c.a), _mm256_fmadd_pd(x.b, y.b, c.b), _mm256_fmadd_pd(x.c, y.c, c.c),
            _mm256_fmadd_pd(x.d, y.d, c.d)};
  }
  static inline Dv zero() {
    const __m256d z = _mm256_setzero_pd();
    return {z, z, z, z};
  }
  static inline __m256d sumcols(Dv x) { return _mm256_add_pd(_mm256_add_pd(x.a, x.b), _mm256_add_pd(x.c, x.d)); }
  static inline __m256d sumrows(Dv x) {
    const __m256d p = _mm256_hadd_pd(x.a, x.b), q = _mm256_hadd_pd(x.c, x.d);
    return _mm256_add_pd(_mm256_permute2f128_pd(p, q, 0x20), _mm256_permute2f128_pd(p, q, 0x31));
  }
#endif
  static inline void sub4(double* y, __m256d v) { _mm256_storeu_pd(y, _mm256_sub_pd(_mm256_loadu_pd(y), v)); }
  static inline void spread(const double* x, double* X) {
    for (int r = 0; r < 4; ++r) _mm256_store_pd(X + 4 * r, _mm256_broadcast_sd(x + r));
  }
  // y -= L x for a row of w tiles; X holds each x_r four times
  template <int W, class R>
  static inline void row_sub(double* y, const R* l, const double* X, int w) {
    const int n = W ? W : w;
    Dv a = mul(lt(l), ld(X));
    for (int p = 1; p < n; ++p) a = fma(lt(l + p * T), ld(X + p * T), a);
    sub4(y, sumcols(a));
  }
  // solve with the diagonal block, leave the spread solution in X; returns the rows below
  template <class R>
  static const R* unit_lower(const R* l, double* xs, double* X, int w) {
    spread(xs, X);
    for (int k = 1; k < w; ++k) {
      row_sub<0>(xs + 4 * k, l, X, k);
      l += (size_t)k * T;
      spread(xs + 4 * k, X + (size_t)k * T);
    }
    return l;
  }
  template <int W, class R>
  void rows_sub(const R* l, const double* X, int w, double* x, const int* r, int n, double* buf, const int* rb,
                int nb_) const {
    const size_t st = (size_t)(W ? W : w) * T;
    for (int i = 0; i < n; ++i, l += st) row_sub<W>(x + 4 * (size_t)r[i], l, X, w);
    for (int i = 0; i < nb_; ++i, l += st) row_sub<W>(buf + 4 * (size_t)rb[i], l, X, w);
  }
  double* xbig() const { return spreadbuf[nth == 1 ? 0 : omp_get_thread_num()].p; }
  mutable std::vector<AlignedBuf<double>> spreadbuf;
  template <class R>
  void forward(int s, double* x, double* buf) const {
    const int w = sc[s + 1] - sc[s], m = (int)(rp[s + 1] - rp[s]), n = nin[s];
    alignas(64) double Xs[4 * T];
    double* X = w <= 4 ? Xs : xbig();
    const R* l = unit_lower<R>(lptr<R>(s), x + 4 * (size_t)sc[s], X, w);
    const int* r = lrow.data() + rp[s];
    switch (w) {
      case 1:
        rows_sub<1>(l, X, w, x, r, n, buf, r + n, m - n);
        break;
      case 2:
        rows_sub<2>(l, X, w, x, r, n, buf, r + n, m - n);
        break;
      case 3:
        rows_sub<3>(l, X, w, x, r, n, buf, r + n, m - n);
        break;
      default:
        rows_sub<0>(l, X, w, x, r, n, buf, r + n, m - n);
    }
  }
  template <class R>
  void forward_top(int s, double* x) const {
    const int w = sc[s + 1] - sc[s];
    const int64_t m = rp[s + 1] - rp[s];
    double *xs = x + 4 * (size_t)sc[s], *buf = tbuf.p + sboff[s];
    std::memset(buf, 0, 4 * (size_t)m * sizeof(double));
    for (int ci = chp[s]; ci < chp[s + 1]; ++ci) {
      const int c = ch[ci];
      const int* rl = rel.data() + rp[c];
      const double* b = tbuf.p + sboff[c];
      const int64_t mc = rp[c + 1] - rp[c];
      for (int64_t a = 0; a < mc; ++a) {
        double* d = rl[a] < w ? xs + 4 * (size_t)rl[a] : buf + 4 * (size_t)(rl[a] - w);
        _mm256_storeu_pd(d, _mm256_add_pd(_mm256_loadu_pd(d), _mm256_loadu_pd(b + 4 * a)));
      }
    }
    double* X = xbig();
    const R* l = unit_lower<R>(lptr<R>(s), xs, X, w);
    for (int64_t i = 0; i < m; ++i) row_sub<0>(buf + 4 * i, l + i * w * T, X, w);
  }
  // y_p -= sum_i L[i][p]' x[r[i]] for W tile columns p of rows with stride st
  template <int W, class R>
  static inline void cols_sub(double* y, const R* l, size_t st, const double* x, const int* r, int64_t m) {
    Dv a[W];
#pragma GCC unroll 4
    for (int p = 0; p < W; ++p) a[p] = zero();
    for (int64_t i = 0; i < m; ++i, l += st) {
      const Dv v = both(x + 4 * (size_t)r[i]);
#pragma GCC unroll 4
      for (int p = 0; p < W; ++p) a[p] = fma(lt(l + p * T), v, a[p]);
    }
#pragma GCC unroll 4
    for (int p = 0; p < W; ++p) sub4(y + 4 * p, sumrows(a[p]));
  }
  template <class R>
  void backward(int s, double* x) const {
    const int w = sc[s + 1] - sc[s];
    double* xs = x + 4 * (size_t)sc[s];
    const double* d = Dinv.p + (size_t)sc[s] * T;
    for (int k = 0; k < w; ++k, d += T) {
      const double* v = xs + 4 * k;
      __m256d y = _mm256_mul_pd(_mm256_load_pd(d), _mm256_broadcast_sd(v));
      y = _mm256_fmadd_pd(_mm256_load_pd(d + 4), _mm256_broadcast_sd(v + 1), y);
      y = _mm256_fmadd_pd(_mm256_load_pd(d + 8), _mm256_broadcast_sd(v + 2), y);
      y = _mm256_fmadd_pd(_mm256_load_pd(d + 12), _mm256_broadcast_sd(v + 3), y);
      _mm256_storeu_pd(xs + 4 * k, y);
    }
    const int64_t m = rp[s + 1] - rp[s];
    const int* r = rows.data() + rp[s];
    const R* l = lptr<R>(s);
    const R* lb = l + (size_t)w * (w - 1) / 2 * T;
    const size_t st = (size_t)w * T;
    int p = 0;
    for (; p + 4 <= w; p += 4) cols_sub<4>(xs + 4 * p, lb + p * T, st, x, r, m);
    if (w - p == 1)
      cols_sub<1>(xs + 4 * p, lb + p * T, st, x, r, m);
    else if (w - p == 2)
      cols_sub<2>(xs + 4 * p, lb + p * T, st, x, r, m);
    else if (w - p == 3)
      cols_sub<3>(xs + 4 * p, lb + p * T, st, x, r, m);
    for (int k = w - 1; k >= 1; --k) {
      const R* lk = l + (size_t)k * (k - 1) / 2 * T;
      const Dv v = both(xs + 4 * k);
      for (int q = 0; q < k; ++q) sub4(xs + 4 * q, sumrows(mul(lt(lk + q * T), v)));
    }
  }

  const double *K_d = nullptr, *K_e = nullptr;
  double K_reg = 0;
  std::vector<int> se_ptr, se_idx;  // edges stored in the columns of each supernode
  // zero the rows [r0, r1) of front s and add the entries of K that belong there
  void load(int s, double* F, int r0, int r1) {
    const int w = sc[s + 1] - sc[s];
    std::memset(F + (size_t)r0 * w * T, 0, (size_t)(r1 - r0) * w * T * sizeof(double));
    for (int k = r0; k < std::min(r1, w); ++k) {
      double* d = F + ((size_t)k * w + k) * T;
      const double* q = K_d + (size_t)(sc[s] + k) * T;
      std::memcpy(d, q, T * sizeof(double));
      d[10] -= K_reg;
      d[15] -= K_reg;
    }
    const int64_t a = lp[s] + (int64_t)r0 * w, b = lp[s] + (int64_t)r1 * w;
    for (int q = se_ptr[s]; q < se_ptr[s + 1]; ++q) {
      const int e = se_idx[q];
      if (epos[e] >= a && epos[e] < b) std::memcpy(F + (epos[e] - lp[s]) * T, K_e + (size_t)e * T, T * sizeof(double));
    }
  }
  void note(int col, const double* d, int n) {
    Odd o{col, n - 2, 0, 1, 0};
    if (n > 2) {
      const double c0 = d[10], c1 = d[11], c2 = d[15], det = c0 * c2 - c1 * c1;
      const double p0 = d[2], q0 = d[3], p1 = d[6], q1 = d[7];  // (lp, th) (lq, th) (lp, v) (lq, v)
      const double x0 = (c2 * p0 - c1 * q0) / det, y0 = (c0 * q0 - c1 * p0) / det, x1 = (c2 * p1 - c1 * q1) / det,
                   y1 = (c0 * q1 - c1 * p1) / det;
      const double a = d[0] - (p0 * x0 + q0 * y0), h = d[1] - (p1 * x0 + q1 * y0), g = d[5] - (p1 * x1 + q1 * y1);
      o.e = 0.5 * (a + g) - std::hypot(0.5 * (a - g), h);
      double u0 = h, u1 = o.e - a;
      if (std::fabs(o.e - g) > std::fabs(u1)) {
        u0 = o.e - g;
        u1 = h;
      }
      const double nn = std::hypot(u0, u1);
      if (nn > 0) {
        o.u0 = u0 / nn;
        o.u1 = u1 / nn;
      }
    }
    std::lock_guard<std::mutex> g(odd_lock);
    odd.push_back(o);
  }
  int pivot(int col, const double* piv, int& tfix) {
    const int n = PIVOT(piv, Dinv.p + (size_t)col * T, 1e-18, tfix);
    if (n != 2) [[unlikely]]
      note(col, piv, n);
    return n;
  }
  // rows [i0, i1) of the undivided column k: divide by the pivot, keep the transposed tiles in U
  void divide(int s, double* F, double* U, int w, int k, int i0, int i1) {
    const Tv d = tload(Dinv.p + (size_t)(sc[s] + k) * T), s0 = pick<0>(d), s1 = pick<1>(d), s2 = pick<2>(d),
             s3 = pick<3>(d);
    for (int i = i0; i < i1; ++i) scale_tile(F + ((size_t)i * w + k) * T, U + ((size_t)i * w + k) * T, s0, s1, s2, s3);
  }
  // copy the finished rows [i0, i1) of a panel to L
  void store(int s, const double* F, int i0, int i1) {
    if (single)
      store_t<float>(s, F, i0, i1);
    else
      store_t<double>(s, F, i0, i1);
  }
  template <class R>
  void store_t(int s, const double* F, int i0, int i1) {
    const int w = sc[s + 1] - sc[s];
    R* l = lptr<R>(s);
    auto put = [&](R* d, const double* f, int64_t n) {
      if constexpr (sizeof(R) == 8)
        std::memcpy(d, f, (size_t)n * T * sizeof(double));
      else if (stream)
        for (int64_t i = 0; i < n; ++i) stream_tile(d + i * T, f + i * T);
      else
        for (int64_t i = 0; i < n; ++i) put_tile(d + i * T, f + i * T);
    };
    for (int i = i0; i < std::min(i1, w); ++i) put(l + (size_t)i * (i - 1) / 2 * T, F + (size_t)i * w * T, i);
    const int a = std::max(i0, w);
    if (i1 > a)
      put(l + ((size_t)w * (w - 1) / 2 + (size_t)(a - w) * w) * T, F + (size_t)a * w * T, (int64_t)(i1 - a) * w);
  }
  // add the rows [a0, a1) of child c: to the pivot columns F, or (LATER) to the update block C
  template <bool LATER>
  void extend_add(int c, int w, double* F, double* C, int a0, int a1) {
    const int* rl = rel.data() + rp[c];
    const int bw = (int)(std::lower_bound(rl, rl + (rp[c + 1] - rp[c]), w) - rl);  // columns that belong to F
    for (int a = LATER ? std::max(a0, bw) : a0; a < a1; ++a) {
      const int ra = rl[a];
      const double* src = cb[c] + tri(a) * T;
      if (LATER) {
        double* e = C + tri(ra - w) * T;
        for (int b = bw; b <= a; ++b) add_tile(e + (size_t)(rl[b] - w) * T, src + (size_t)b * T);
      } else {
        double* d = F + (size_t)ra * w * T;
        for (int b = 0, e = std::min(a + 1, bw); b < e; ++b) add_tile(d + (size_t)rl[b] * T, src + (size_t)b * T);
      }
    }
  }

  // Front s factored by p threads together (SPMD, every thread calls this). Row group g (NB rows)
  // belongs to thread g % p in every phase, so rows stay in their owner's cache. The owner of a
  // group factors its diagonal block as soon as the previous columns are done and raises a flag.
  static constexpr int NB = 4;
  struct alignas(64) Flag {
    std::atomic<int> v{0};
  };
  std::vector<Flag> ready, level_next;
  void block_cols(int s, double* F, double* U, int w, int kb, int ke, int i0,
                  int i1) {  // rows [i0, i1), below the block
    const size_t st = (size_t)w * T;
    gemm_block(F + i0 * st, U, st, i1 - i0, kb, ke);
    for (int k = kb; k < ke; ++k) {
      if (k > kb)
        gemm_col(F + (i0 * st + (size_t)k * T), st, F + i0 * st + (size_t)kb * T, st, U + k * st + (size_t)kb * T,
                 i1 - i0, k - kb);
      divide(s, F, U, w, k, i0, i1);
    }
  }
  void block_diag(int s, double* F, double* U, int w, int kb, int ke, int& tneg, int& tfix) {
    const size_t st = (size_t)w * T;
    gemm_block(F + kb * st, U, st, ke - kb, kb, ke);
    for (int k = kb; k < ke; ++k) {
      if (k > kb)
        gemm_col(F + (k * st + (size_t)k * T), st, F + k * st + (size_t)kb * T, st, U + k * st + (size_t)kb * T, ke - k,
                 k - kb);
      tneg += pivot(sc[s] + k, F + (k * st + (size_t)k * T), tfix);
      divide(s, F, U, w, k, k + 1, ke);
    }
  }
  void front_par(int s, double* C, double* U, int t, int p, int& tneg, int& tfix) {
    const int w = sc[s + 1] - sc[s], m = (int)(rp[s + 1] - rp[s]), nr = w + m, Gw = (w + NB - 1) / NB;
    double* F = Ltop.p + ptop[s] * T;
    const size_t st = (size_t)w * T;
    // groups: rows [lo(g), lo(g + 1)); the last pivot group may be short, rows below start a new one
    auto lo = [&](int g) { return g < Gw ? g * NB : std::min(nr, w + (g - Gw) * NB); };
    const int GG = Gw + (m + NB - 1) / NB;
    for (int g = t; g < GG; g += p) {
      const int r0 = lo(g), r1 = g + 1 == Gw ? w : lo(g + 1);
      load(s, F, r0, r1);
    }
    auto children = [&]<bool LATER>() {
      for (int ci = chp[s]; ci < chp[s + 1]; ++ci) {
        const int c = ch[ci], mc = (int)(rp[c + 1] - rp[c]);
        const int* rl = rel.data() + rp[c];
        for (int a = 0; a < mc;) {
          const int g = rl[a] < w ? rl[a] / NB : Gw + (rl[a] - w) / NB, r1 = g + 1 == Gw ? w : lo(g + 1);
          int e = a + 1;
          while (e < mc && rl[e] < r1) ++e;
          if (g % p == t) extend_add<LATER>(c, w, F, C, a, e);
          a = e;
        }
      }
    };
    children.template operator()<false>();
    const int base = flagbase;
    auto wait = [&](int g) {
      for (int k = 0; ready[g].v.load(std::memory_order_acquire) != base + 1; ++k) {
        _mm_pause();
        if (k > 20000) sched_yield();
      }
    };
    if (t == 0) {
      block_diag(s, F, U, w, 0, std::min(NB, w), tneg, tfix);
      ready[0].v.store(base + 1, std::memory_order_release);
    }
    for (int b = 0; b < Gw; ++b) {
      const int kb = b * NB, ke = std::min(w, kb + NB);
      wait(b);
      for (int g = b + 1 + ((t - (b + 1)) % p + p) % p; g < GG; g += p) {
        const int r0 = lo(g), r1 = g + 1 == Gw ? w : lo(g + 1);
        block_cols(s, F, U, w, kb, ke, r0, r1);
        if (g == b + 1 && g < Gw) {
          block_diag(s, F, U, w, r0, r1, tneg, tfix);
          ready[g].v.store(base + 1, std::memory_order_release);
        }
      }
    }
    bar.wait(p);
    for (int g = Gw + ((t - Gw) % p + p) % p; g < GG; g += p)
      syrk(C, F + w * st, U + w * st, w, lo(g) - w, lo(g + 1) - w);
    children.template operator()<true>();
    for (int g = t; g < GG; g += p) store(s, F, lo(g), g + 1 == Gw ? w : lo(g + 1));
    if (t == 0) ++flagbase;
    bar.wait(p);
  }
  int flagbase = 0;

  void front(int s, double* F, double* C, double* U, int& tneg, int& tfix) {
    const int w = sc[s + 1] - sc[s], m = (int)(rp[s + 1] - rp[s]), nr = w + m;
    const size_t st = (size_t)w * T;
    load(s, F, 0, nr);
    for (int ci = chp[s]; ci < chp[s + 1]; ++ci)
      extend_add<false>(ch[ci], w, F, C, 0, (int)(rp[ch[ci] + 1] - rp[ch[ci]]));
    for (int kb = 0; kb < w; kb += NB) {
      const int ke = std::min(w, kb + NB);
      block_diag(s, F, U, w, kb, ke, tneg, tfix);
      block_cols(s, F, U, w, kb, ke, ke, nr);
    }
    syrk(C, F + w * st, U + w * st, w, 0, m);
    for (int ci = chp[s]; ci < chp[s + 1]; ++ci)
      extend_add<true>(ch[ci], w, F, C, 0, (int)(rp[ch[ci] + 1] - rp[ch[ci]]));
    store(s, F, 0, nr);
  }

  void schedule() {
    maxw_ = 1;
    for (int s = 0; s < ns; ++s) maxw_ = std::max(maxw_, sc[s + 1] - sc[s]);
    cb.assign(ns, nullptr);
    std::vector<int64_t> sub(ns);
    std::vector<int> first(ns);
    int64_t total = 0;
    for (int s = 0; s < ns; ++s) {
      sub[s] = 0;
      first[s] = s;
    }
    for (int s = 0; s < ns; ++s) {
      sub[s] += flops_s[s];
      total += flops_s[s];
      if (spar[s] >= 0) {
        sub[spar[s]] += sub[s];
        first[spar[s]] = std::min(first[spar[s]], first[s]);
      }
    }
    const double lim = nth > 1 ? double(total) / (nth * 6.0) : 1e300;
    task_first.clear();
    task_root.clear();
    top.clear();
    std::vector<char> istop(ns, 0);
    for (int s = 0; s < ns; ++s) istop[s] = double(sub[s]) > lim;
    for (int s = 0; s < ns; ++s)
      if (!istop[s] && (spar[s] < 0 || istop[spar[s]])) {
        task_first.push_back(first[s]);
        task_root.push_back(s);
      }
    {
      double sum = 0, run = 0;
      for (int r : task_root) sum += (double)sub[r];
      task_part.assign(nth + 1, (int)task_root.size());
      task_part[0] = 0;
      int t = 1;
      for (size_t i = 0; i < task_root.size(); ++i) {
        run += (double)sub[task_root[i]];
        while (t < nth && run >= sum * t / nth) task_part[t++] = (int)i + 1;
      }
    }
    se_ptr.assign(ns + 1, 0);
    se_idx.resize(ne);
    {
      std::vector<int> es(ne);
      for (int e = 0; e < ne; ++e) {
        es[e] = (int)(std::upper_bound(lp.begin(), lp.begin() + ns + 1, epos[e]) - lp.begin()) - 1;
        ++se_ptr[es[e] + 1];
      }
      for (int s = 0; s < ns; ++s) se_ptr[s + 1] += se_ptr[s];
      std::vector<int> f(se_ptr.begin(), se_ptr.end() - 1);
      for (int e = 0; e < ne; ++e) se_idx[f[es[e]]++] = e;
    }
    // solve phase: row targets of each task
    lrow.assign(rows.begin(), rows.end());
    nin.assign(ns, 0);
    tboff.assign(1, 0);
    for (size_t t = 0; t < task_root.size(); ++t) {
      const int rt = task_root[t], end = sc[rt + 1];
      const int *a = rows.data() + rp[rt], *b = rows.data() + rp[rt + 1];
      for (int s = task_first[t]; s <= rt; ++s)
        for (int64_t i = rp[s]; i < rp[s + 1]; ++i)
          if (rows[i] >= end)
            lrow[i] = (int)(std::lower_bound(a, b, rows[i]) - a);
          else
            ++nin[s];
      tboff.push_back(tboff.back() + 4 * (rp[rt + 1] - rp[rt]) + 8);
    }
    sboff.assign(ns, 0);
    for (size_t t = 0; t < task_root.size(); ++t) sboff[task_root[t]] = tboff[t];
    {
      int64_t off = tboff.back();
      for (int s = 0; s < ns; ++s)
        if (istop[s]) {
          sboff[s] = off;
          off += 4 * (rp[s + 1] - rp[s]) + 8;
        }
      tbuf.resize((size_t)off);
    }
    {
      int64_t off = 0, big = 0;
      ptop.assign(ns, -1);
      for (int s = 0; s < ns; ++s) {
        const int64_t sz = (sc[s + 1] - sc[s]) * (sc[s + 1] - sc[s] + rp[s + 1] - rp[s]);
        if (istop[s]) {
          ptop[s] = off;
          off += sz;
        } else
          big = std::max(big, sz);
      }
      Ltop.resize((size_t)off * T);
      panel.resize(nth);
      for (auto& q : panel) q.resize((size_t)big * T);
    }
    // levels of the top part
    std::vector<int> lev(ns, 0);
    int nl = 0;
    for (int s = 0; s < ns; ++s)
      if (istop[s]) {
        nl = std::max(nl, lev[s] + 1);
        if (spar[s] >= 0) lev[spar[s]] = std::max(lev[spar[s]], lev[s] + 1);
      }
    level_ptr.assign(1, 0);
    level_par.clear();
    for (int l = 0; l < nl; ++l) {
      const size_t b = top.size();
      double sum = 0;
      for (int s = 0; s < ns; ++s)
        if (istop[s] && lev[s] == l) {
          top.push_back(s);
          sum += (double)flops_s[s];
        }
      std::sort(top.begin() + b, top.end(), [&](int x, int y) { return flops_s[x] > flops_s[y]; });
      size_t e = b;
      while (nth > 1 && e < top.size() && (double)flops_s[top[e]] > std::max(1.5e5, 0.6 * sum / nth)) ++e;
      level_par.push_back((int)e);
      level_ptr.push_back((int)top.size());
    }
    // memory
    work.clear();
    work.resize(nth);
    spreadbuf.clear();
    spreadbuf.resize(nth);
    ready = std::vector<Flag>(maxw_ / NB + 2);
    level_next = std::vector<Flag>(level_ptr.size());
    flagbase = 0;
    for (auto& b : spreadbuf) b.resize((size_t)maxw_ * T);
    for (auto& b : work) b.resize((size_t)maxfront * maxw_ * T);
    topoff.assign(ns, 0);
    int64_t off = 0;
    auto place = [&](int s) {
      topoff[s] = off;
      off += tri(rp[s + 1] - rp[s]) * T;
    };
    for (int s : task_root) place(s);
    for (int s : top) place(s);
    topcb.resize((size_t)std::max<int64_t>(off, 1));
    stackbuf.clear();
    stackbuf.resize(task_root.size());
    for (size_t t = 0; t < task_root.size(); ++t) {
      int64_t cur = 0, peak = 0;
      std::vector<int64_t> stk;
      for (int s = task_first[t]; s <= task_root[t]; ++s) {
        const int64_t m = tri(rp[s + 1] - rp[s]);
        peak = std::max(peak, cur + m);
        for (int c = chp[s]; c < chp[s + 1]; ++c) cur -= tri(rp[ch[c] + 1] - rp[ch[c]]);
        cur += m;
      }
      stackbuf[t].resize((size_t)(peak + 1) * T);
    }
  }
};

}  // namespace kkt
