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

// Lets the idle threads of a search join the loops of a busy one.
#pragma once
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <memory>
#include <type_traits>
#include <vector>

namespace uc {

class Crew {
 public:
  explicit Crew(int size) : size_(size), ranges_(new Range[size_t(size)]) {}
  int size() const { return size_; }

  // Calls f(i, member) for every i < n, in blocks of `grain`. The calling thread is member 0; those in
  // help() take part. Only one thread at a time may lead. In long loops, every member has a part of its own to
  // begin with, the same one whenever n is the same: what belongs to these i stays in its cache.
  template <class F>
  void run(int n, int grain, F&& f) {
    if (n <= grain || helpers_.load(std::memory_order_relaxed) == 0) {
      for (int i = 0; i < n; ++i) f(i, 0);
      return;
    }
    call_ = [](void* c, int a, int b, int member) {
      for (int i = a; i < b; ++i) (*static_cast<std::remove_reference_t<F>*>(c))(i, member);
    };
    arg_ = const_cast<void*>(static_cast<const void*>(&f)), grain_ = grain;
    parts_ = n >= 8 * size_ && n >= size_ * grain ? size_ : 1;
    for (int m = 0; m < parts_; ++m) ranges_[m].next.store(int(long(n) * m / parts_), std::memory_order_relaxed), ranges_[m].end = int(long(n) * (m + 1) / parts_);
    ++job_;                                          // odd: open
    work(0);
    ++job_;
    while (inside_.load() != 0) __builtin_ia32_pause();
  }
  // Takes part in the leader's loops until stop() returns true.
  template <class Stop>
  void help(int member, Stop stop) {
    ++helpers_;
    for (long last = 0; !stop();)
      for (int k = 0; k < 50; ++k) {
        __builtin_ia32_pause();
        long j = job_.load(std::memory_order_relaxed);
        if (j % 2 == 0 || j == last) continue;
        // Enter first, then look again: once the leader has closed a job and seen nobody inside,
        // nobody can still get at it.
        ++inside_;
        if (j = job_.load(); j % 2) work(member), last = j;
        --inside_;
      }
    --helpers_;
  }
  // Runs f(crew) with `threads` threads, all but the calling one as helpers.
  template <class F>
  static void lead(int threads, F&& f) {
    Crew crew(threads);
    std::atomic<bool> over{false};
#pragma omp parallel num_threads(threads)
    {
      if (const int id = omp_get_thread_num(); id == 0) f(crew), over = true;
      else crew.help(id, [&] { return over.load(); });
    }
  }

 private:
  void work(int member) {
    for (int k = 0; k < parts_; ++k) {
      Range& r = ranges_[(member + k) % parts_];
      while (r.next.load(std::memory_order_relaxed) < r.end)
        if (const int a = r.next.fetch_add(grain_, std::memory_order_relaxed); a < r.end) call_(arg_, a, std::min(a + grain_, r.end), member);
    }
  }
  const int size_;
  void (*call_)(void*, int, int, int) = nullptr;
  void* arg_ = nullptr;
  int grain_ = 1, parts_ = 1;
  struct alignas(64) Range { std::atomic<int> next{0}; int end = 0; };
  std::unique_ptr<Range[]> ranges_;
  alignas(64) std::atomic<long> job_{0};
  alignas(64) std::atomic<int> inside_{0};
  alignas(64) std::atomic<int> helpers_{0};
};

// The same loop for a crew or, without one, for the calling thread alone.
template <class F>
void share(Crew* crew, int n, int grain, F&& f) {
  if (crew) return crew->run(n, grain, f);
  for (int i = 0; i < n; ++i) f(i, 0);
}

// Sums of `width` numbers over all i < n, where f(i, sum, member) adds what belongs to i.
template <class F>
std::vector<double> sum_up(Crew* crew, int n, int grain, int width, F&& f) {
  const size_t members = crew ? size_t(crew->size()) : 1, wide = size_t(width + 15) / 8 * 8;  // no cache line belongs to two members
  std::vector<double> sum(members * wide, 0.0);
  share(crew, n, grain, [&](int i, int member) { f(i, sum.data() + size_t(member) * wide, member); });
  for (size_t m = 1; m < members; ++m) for (int i = 0; i < width; ++i) sum[size_t(i)] += sum[m * wide + size_t(i)];
  sum.resize(size_t(width));
  return sum;
}

}  // namespace uc
