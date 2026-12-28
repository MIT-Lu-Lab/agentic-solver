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

// Exact score of a solution, computed independently of the solver's own bookkeeping.
//   acuc-check problem.json solution.json
#include <chrono>

#include "score.hpp"

int main(int c, char** v) {
  if (c < 3) {
    std::puts("usage: acuc-check problem.json solution.json");
    return 2;
  }
  auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
  const double t0 = now();
  uc::Problem P;
  P.read(v[1]);
  const double t1 = now();
  uc::Solution S;
  S.read(P, v[2]);
  const double t2 = now();
  uc::Security sec(P);
  const double t3 = now();
  const auto R = uc::evaluate(P, S, sec);
  const double t4 = now();
  R.print();
  std::printf("read %.3f solution %.3f setup %.3f evaluate %.3f\n", t1 - t0, t2 - t1, t3 - t2, t4 - t3);
}
