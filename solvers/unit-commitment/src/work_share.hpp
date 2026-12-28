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

// Lets threads that have run out of work take over parts of what busy ones are doing.
#pragma once
#include <algorithm>
#include <atomic>
#include <functional>
#include <mutex>
#include <vector>

namespace uc {

// Several threads may call run() at the same time, in contrast to Crew.
class WorkShare {
 public:
  // Calls f(i) for every i < n and returns when all calls are done.
  void run(int n, const std::function<void(int)>& f) {
    Batch b{f, n};
    if (n > 1) {
      std::lock_guard<std::mutex> l(mu_);
      batches_.push_back(&b), ++open_;
    }
    work(b);
    if (n > 1) {
      {
        std::lock_guard<std::mutex> l(mu_);
        batches_.erase(std::find(batches_.begin(), batches_.end(), &b)), --open_;
      }
      while (b.inside.load() != 0) __builtin_ia32_pause();
    }
  }
  bool wanted() const { return open_.load(std::memory_order_relaxed) > 0; }
  // Takes part in one of the calls of run(). Returns false if there is nothing to do.
  bool help() {
    if (!wanted()) return false;
    Batch* b = nullptr;
    {
      std::lock_guard<std::mutex> l(mu_);
      for (Batch* c : batches_) if (c->next.load() < c->n) { b = c, ++b->inside; break; }
    }
    if (!b) return false;
    work(*b);
    --b->inside;
    return true;
  }

 private:
  struct Batch {
    const std::function<void(int)>& f;
    const int n;
    std::atomic<int> next{0}, inside{0};  // helpers that hold a reference
  };
  static void work(Batch& b) {
    for (int i; (i = b.next++) < b.n;) b.f(i);
  }
  std::mutex mu_;
  std::vector<Batch*> batches_;
  std::atomic<int> open_{0};
};

}  // namespace uc
