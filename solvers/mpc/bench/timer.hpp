// Serialized TSC timer (constant_tsc/nonstop_tsc required, true on this class of machines).
#pragma once
#include <x86intrin.h>

#include <chrono>
#include <cstdint>

namespace bench {

inline uint64_t tic() {
  _mm_lfence();
  uint64_t t = __rdtsc();
  _mm_lfence();
  return t;
}
inline uint64_t toc() {
  unsigned aux;
  uint64_t t = __rdtscp(&aux);
  _mm_lfence();
  return t;
}
inline double tsc_ns() {  // nanoseconds per TSC tick
  static const double v = [] {
    auto w0 = std::chrono::steady_clock::now();
    uint64_t c0 = tic();
    while (std::chrono::steady_clock::now() - w0 < std::chrono::milliseconds(50)) {
    }
    auto w1 = std::chrono::steady_clock::now();
    uint64_t c1 = toc();
    return std::chrono::duration<double, std::nano>(w1 - w0).count() / double(c1 - c0);
  }();
  return v;
}
inline uint64_t timer_overhead() {  // ticks of an empty tic/toc pair
  static const uint64_t v = [] {
    uint64_t best = ~0ull;
    for (int i = 0; i < 10000; i++) {
      uint64_t a = tic(), b = toc();
      if (b - a < best) best = b - a;
    }
    return best;
  }();
  return v;
}

}  // namespace bench
