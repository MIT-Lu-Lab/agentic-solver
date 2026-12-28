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

// Thin layer over the vector extensions of GCC.
#pragma once
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define AMPC_INLINE inline __attribute__((always_inline))
#define AMPC_FLAT __attribute__((always_inline))  // for lambdas: [&](int i) AMPC_FLAT {...}

namespace ampc {

// 32-byte vectors are the default with AVX-512, too: the systems are small, so that wider vectors
// mostly hold padding, and the kernels below are tuned for eight floats.
#if !defined(AMPC_VEC_BYTES)
#define AMPC_VEC_BYTES 32
#endif
inline constexpr int kVecBytes = AMPC_VEC_BYTES;

// Calls f(A), ..., f(B - 1). Loops unrolled this way consist of straight-line code from the start,
// so that the compiler keeps small arrays in registers; it does not after unrolling by pragma.
template <int A, class F, int... I>
AMPC_INLINE void unroll_sequence(F&& f, std::integer_sequence<int, I...>) {
  (f(A + I), ...);
}
template <int A, int B, class F>
AMPC_INLINE void unroll(F&& f) {
  if constexpr (B > A) unroll_sequence<A>(f, std::make_integer_sequence<int, B - A>{});
}

template <class T, int W>
struct VecOf {
  typedef T type __attribute__((vector_size(W * sizeof(T))));
};
template <class T, int W>
using Vec = typename VecOf<T, W>::type;

template <class T>
inline constexpr int kLanes = kVecBytes / int(sizeof(T));

template <class T>
constexpr int pad_to_vec(int n) {
  return (n + kLanes<T> - 1) / kLanes<T> * kLanes<T>;
}

template <class V, class T>
AMPC_INLINE V loadu(const T* p) {
  V v;
  std::memcpy(&v, p, sizeof(V));
  return v;
}
template <class V, class T>
AMPC_INLINE void storeu(T* p, V v) {
  std::memcpy(p, &v, sizeof(V));
}
// Loads n lanes and possibly more behind them; exactly n if n is a full or half vector.
template <class V, class T>
AMPC_INLINE V load_lanes(const T* p, int n) {
#if defined(__AVX2__)
  if constexpr (std::is_same_v<V, typename VecOf<float, 8>::type>)
    if (n == 4) return (V)_mm256_zextps128_ps256(_mm_loadu_ps(p));
#endif
  (void)n;
  return loadu<V>(p);
}
// Stores the upper half of the lanes.
template <class V, class T>
AMPC_INLINE void store_upper_half(T* p, V v) {
#if defined(__AVX2__)
  if constexpr (std::is_same_v<V, typename VecOf<float, 8>::type>) {
    _mm_storeu_ps(p, _mm256_extractf128_ps((__m256)v, 1));
    return;
  }
#endif
  std::memcpy(p, reinterpret_cast<const char*>(&v) + sizeof(V) / 2, sizeof(V) / 2);
}
template <class V, class T>
AMPC_INLINE V splat(T s) {
  return s - V{};
}
template <class V>
AMPC_INLINE V vmin(V a, V b) {
#if defined(__AVX2__)
  if constexpr (std::is_same_v<V, Vec<float, 8>>) return (V)_mm256_min_ps((__m256)a, (__m256)b);
  if constexpr (std::is_same_v<V, Vec<double, 4>>)
    return (V)_mm256_min_pd((__m256d)a, (__m256d)b);
#endif
  return a < b ? a : b;
}
template <class V>
AMPC_INLINE V vmax(V a, V b) {
#if defined(__AVX2__)
  if constexpr (std::is_same_v<V, Vec<float, 8>>) return (V)_mm256_max_ps((__m256)a, (__m256)b);
  if constexpr (std::is_same_v<V, Vec<double, 4>>)
    return (V)_mm256_max_pd((__m256d)a, (__m256d)b);
#endif
  return a > b ? a : b;
}

// True if any lane of an integer mask vector is set.
template <class M>
AMPC_INLINE bool any(M m) {
#if defined(__AVX2__)
  if constexpr (sizeof(M) == 32) {
    __m256i v;
    std::memcpy(&v, &m, 32);
    return !_mm256_testz_si256(v, v);
  }
#endif
  uint64_t w[sizeof(M) / 8], acc = 0;
  std::memcpy(w, &m, sizeof(M));
  for (uint64_t x : w) acc |= x;
  return acc != 0;
}

// Broadcasts of the entries of a vector in memory, or of the lanes of R vectors in registers.
template <class T>
struct EntriesOf {
  const T* p;
  AMPC_INLINE Vec<T, kLanes<T>> operator()(int j) const { return splat<Vec<T, kLanes<T>>>(p[j]); }
};
template <class T, int R>
struct LanesOf {
  using V = Vec<T, kLanes<T>>;
  static constexpr int L = kLanes<T>;
#if defined(__AVX2__)
  static constexpr bool kShuffle = std::is_same_v<V, Vec<float, 8>>;
#else
  static constexpr bool kShuffle = false;
#endif
  V half[kShuffle ? 2 * R : 1];  // each half of the vectors, duplicated
  alignas(kVecBytes) T mem[kShuffle ? 1 : R * L];

  AMPC_INLINE explicit LanesOf(const V* v) {
#if defined(__AVX2__)
    if constexpr (kShuffle) {
      unroll<0, R>([&](int r) AMPC_FLAT {
        half[2 * r] = (V)_mm256_permute2f128_ps((__m256)v[r], (__m256)v[r], 0x00);
        half[2 * r + 1] = (V)_mm256_permute2f128_ps((__m256)v[r], (__m256)v[r], 0x11);
      });
    }
#endif
    if constexpr (!kShuffle) std::memcpy(mem, v, sizeof(mem));
  }
  AMPC_INLINE V operator()(int j) const {
#if defined(__AVX2__)
    if constexpr (kShuffle) {
      const __m256 h = (__m256)half[j / 4];
      switch (j % 4) {
        case 0: return (V)_mm256_permute_ps(h, 0x00);
        case 1: return (V)_mm256_permute_ps(h, 0x55);
        case 2: return (V)_mm256_permute_ps(h, 0xaa);
        default: return (V)_mm256_permute_ps(h, 0xff);
      }
    }
#endif
    return splat<V>(mem[j]);
  }
};

// y += M v for the rows [R0, R1) (counted in vectors) of a column-major matrix with C columns and
// leading dimension LD vectors; v(j) returns a vector filled with entry j. Several accumulator
// sets, summed pairwise, shorten the dependency chain of the multiply-adds.
template <class T, int LD, int R0, int R1, int C, class Entry>
AMPC_INLINE void gemv(const T* __restrict M, const Entry& v, Vec<T, kLanes<T>>* __restrict y) {
  using V = Vec<T, kLanes<T>>;
  constexpr int R = R1 - R0;
  if constexpr (R > 0 && C > 0) {
    constexpr int U0 = R <= 2 ? 4 : R <= 4 ? 3 : R <= 6 ? 2 : 1;
    constexpr int U = U0 < C ? U0 : C;
    const V* m = reinterpret_cast<const V*>(M) + R0;
    V acc[U][R];
    unroll<0, C>([&](int j) AMPC_FLAT {
      const V s = v(j);
      unroll<0, R>([&](int r) AMPC_FLAT {
        if (j == 0) acc[0][r] = y[r] + m[r] * s;
        else if (j < U) acc[j][r] = m[j * LD + r] * s;
        else acc[j % U][r] += m[j * LD + r] * s;
      });
    });
    unroll<0, 3>([&](int i) AMPC_FLAT {
      unroll<0, U>([&](int u) AMPC_FLAT {
        const int h = 1 << i;
        if (u % (2 * h) == 0 && u + h < U)
          unroll<0, R>([&](int r) AMPC_FLAT { acc[u][r] += acc[u + h][r]; });
      });
    });
    unroll<0, R>([&](int r) AMPC_FLAT { y[r] = acc[0][r]; });
  }
}

// Lane i of the result is the sum of all lanes of a[i].
template <class V, int W>
AMPC_INLINE V sum_lanes(V (&a)[W]) {
  if constexpr (W == 8 && sizeof(V) == 32) {
    using I = decltype(a[0] < a[0]);
    unroll<0, 4>([&](int i) AMPC_FLAT {
      a[i] = __builtin_shuffle(a[2 * i], a[2 * i + 1], I{0, 8, 1, 9, 4, 12, 5, 13}) +
             __builtin_shuffle(a[2 * i], a[2 * i + 1], I{2, 10, 3, 11, 6, 14, 7, 15});
    });
    unroll<0, 2>([&](int i) AMPC_FLAT {
      a[i] = __builtin_shuffle(a[2 * i], a[2 * i + 1], I{0, 1, 8, 9, 4, 5, 12, 13}) +
             __builtin_shuffle(a[2 * i], a[2 * i + 1], I{2, 3, 10, 11, 6, 7, 14, 15});
    });
    return __builtin_shuffle(a[0], a[1], I{0, 1, 2, 3, 8, 9, 10, 11}) +
           __builtin_shuffle(a[0], a[1], I{4, 5, 6, 7, 12, 13, 14, 15});
  } else {
    V s{};
    for (int i = 0; i < W; i++)
      for (int l = 0; l < W; l++) s[i] += a[i][l];
    return s;
  }
}

// y += M'v for a column-major matrix with R vectors per column.
template <class T, int R, int C>
AMPC_INLINE void gemv_transposed(const T* __restrict M, const Vec<T, kLanes<T>>* __restrict v,
                                 Vec<T, kLanes<T>>* __restrict y) {
  using V = Vec<T, kLanes<T>>;
  constexpr int L = kLanes<T>;
  const V* m = reinterpret_cast<const V*>(M);
  unroll<0, (C + L - 1) / L>([&](int g) AMPC_FLAT {
    V a[L];
    unroll<0, L>([&](int i) AMPC_FLAT {
      a[i] = V{};
      if (g * L + i < C) {
        const V* col = m + (g * L + i) * R;
        a[i] = col[0] * v[0];
        unroll<1, R>([&](int r) AMPC_FLAT { a[i] += col[r] * v[r]; });
      }
    });
    y[g] += sum_lanes(a);
  });
}

}  // namespace ampc
