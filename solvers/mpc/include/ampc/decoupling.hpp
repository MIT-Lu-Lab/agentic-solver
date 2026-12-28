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

// Detection of dynamics that split into independent single-input axes.
#pragma once
#include <array>
#include <numeric>

#include "problem.hpp"

namespace ampc {

// state[s][a] is the index of the s-th state of axis a; axis a is driven by input a only.
template <int NX, int NU>
struct AxisMap {
  static constexpr int NS = NX / NU;
  bool valid = false;
  bool contiguous = false;  // state[s][a] == s*NU + a
  int state[NS > 0 ? NS : 1][NU] = {};
};

// The problem decouples if the graph whose edges are the nonzeros of A, B, P and Pref falls apart
// into NU components with one input and NX/NU states each.
template <int NX, int NU, int N>
AxisMap<NX, NU> find_axes(const Problem<NX, NU, N>& pb) {
  AxisMap<NX, NU> map;
  if constexpr (NX % NU == 0) {
    std::array<int, NX + NU> root;
    std::iota(root.begin(), root.end(), 0);
    auto find = [&](int i) {
      while (root[i] != i) i = root[i];
      return i;
    };
    auto join = [&](int i, int j) { root[find(i)] = find(j); };
    for (int i = 0; i < NX; i++) {
      for (int j = 0; j < NX; j++)
        if (pb.A[i * NX + j] != 0 || pb.P[i * NX + j] != 0 || pb.Pref[i * NX + j] != 0) join(i, j);
      for (int j = 0; j < NU; j++)
        if (pb.B[i * NU + j] != 0) join(i, NX + j);
    }
    map.contiguous = true;
    for (int a = 0; a < NU; a++) {
      for (int b = 0; b < a; b++)
        if (find(NX + a) == find(NX + b)) return map;
      int s = 0;
      for (int i = 0; i < NX; i++)
        if (find(i) == find(NX + a)) {
          if (s == map.NS) return map;
          map.contiguous &= i == s * NU + a;
          map.state[s++][a] = i;
        }
      if (s != map.NS) return map;
    }
    map.valid = true;
  }
  return map;
}

}  // namespace ampc
