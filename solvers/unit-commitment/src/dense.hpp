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

// Small dense kernels.
#pragma once

namespace uc::dense {

// Four sums at a time; the additions of a single one would wait for each other.
inline double dot(const double* a, const double* b, int n) {
  typedef double Lane __attribute__((vector_size(64), aligned(8), may_alias));
  Lane s[4] = {};
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    const Lane *p = reinterpret_cast<const Lane*>(a + i), *q = reinterpret_cast<const Lane*>(b + i);
    s[0] += p[0] * q[0], s[1] += p[1] * q[1], s[2] += p[2] * q[2], s[3] += p[3] * q[3];
  }
  for (; i + 8 <= n; i += 8) s[0] += *reinterpret_cast<const Lane*>(a + i) * *reinterpret_cast<const Lane*>(b + i);
  const Lane t = (s[0] + s[1]) + (s[2] + s[3]);
  double r = 0;
  for (int k = 0; k < 8; ++k) r += t[k];
  for (; i < n; ++i) r += a[i] * b[i];
  return r;
}

}  // namespace uc::dense
