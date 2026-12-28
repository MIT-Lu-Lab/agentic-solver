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

#include <malloc.h>
#include <omp.h>
#include <sched.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "solver.hpp"

// One core per thread. Threads that migrate between cores make short parallel loops up to a
// hundred times slower.
static void pin_threads(int threads) {
  cpu_set_t allowed;
  if (sched_getaffinity(0, sizeof allowed, &allowed)) return;
  std::vector<int> cpus;
  for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &allowed)) cpus.push_back(c);
  if (int(cpus.size()) < threads) return;
#pragma omp parallel num_threads(threads)
  {
    cpu_set_t mine;
    CPU_ZERO(&mine);
    CPU_SET(cpus[omp_get_thread_num()], &mine);
    sched_setaffinity(0, sizeof mine, &mine);
  }
}

int main(int argc, char** argv) {
  const char *file = nullptr, *out = nullptr;
  uc::SolverOptions opt;
  bool pin = true;
  for (int i = 1; i < argc; ++i) {
    auto is = [&](const char* s) { return !std::strcmp(argv[i], s) && i + 1 < argc; };
    if (is("-t")) opt.threads = std::atoi(argv[++i]);
    else if (is("-g")) opt.gap = std::atof(argv[++i]);
    else if (is("-l")) opt.time_limit = std::atof(argv[++i]);
    else if (is("-o")) out = argv[++i];
    else if (!std::strcmp(argv[i], "-q")) opt.verbose = 0;
    else if (!std::strcmp(argv[i], "--no-pin")) pin = false;
    else file = argv[i];
  }
  if (!file) {
    std::fprintf(stderr, "usage: ucsolve [-t threads] [-g gap] [-l seconds] [-q] [--no-pin] [-o solution.json] instance.json.gz\n");
    return 2;
  }
  // Keep the memory that is freed: returning it to the system and getting it back takes longer than small instances do.
  mallopt(M_TRIM_THRESHOLD, 1 << 30), mallopt(M_MMAP_THRESHOLD, 1 << 30), mallopt(M_TOP_PAD, 1 << 20);
  if (pin) pin_threads(opt.threads);
  try {
    const double t0 = omp_get_wtime();
    const uc::Instance I = uc::read_instance(file);
    const double t1 = omp_get_wtime();
    const uc::SolverResult r = uc::solve(I, opt);
    if (r.bound >= uc::kInf) {
      std::printf("INFEASIBLE %s read %.4f solve %.4f\n", file, t1 - t0, r.t_total);
      return 3;
    }
    std::string what;
    const uc::Network net(I, nullptr);
    const double viol = r.best.valid() ? uc::max_violation(I, r.best, &net, &what) : -1;
    std::printf("RESULT %s read %.4f solve %.4f root %.4f obj %.6f bound %.6f gap %.3e nodes %ld violation %.2e %s\n", file, t1 - t0,
                r.t_total, r.t_root, r.best.cost, r.bound, r.gap, r.nodes, viol, viol > 1e-6 ? what.c_str() : "");
    if (out && r.best.valid()) uc::write_solution(I, r.best, out);
    return r.best.valid() ? 0 : 1;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
}
