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

// Front end: analyses the problem structure once and dispatches to the matching algorithm.
#pragma once
#include <cmath>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <variant>

#include "axis_solver.hpp"
#include "cone_solver.hpp"
#include "dense_solver.hpp"

namespace ampc {

template <int NX, int NU, int N>
class Solver {
  struct None {};
  using Dense = DenseSolver<NX, NU, N>;
  using Axis = std::conditional_t<NX % NU == 0, AxisSolver<NX, NU, N>, None>;
  using Cone = std::conditional_t<NX % NU == 0 && NU == 3, ConeSolver<NX, N>, None>;

 public:
  void setup(const Problem<NX, NU, N>& pb, const Options& opt) {
    const auto axes = find_axes(pb);
    if (pb.input_cone) {
      if constexpr (!std::is_same_v<Cone, None>)
        if (axes.valid && !pb.state_box) {
          impl_.template emplace<std::unique_ptr<Cone>>(std::make_unique<Cone>())
              ->setup(pb, axes, opt);
          return;
        }
      throw std::invalid_argument(
          "ampc: input cones require three decoupled axes and no state bounds");
    }
    if constexpr (!std::is_same_v<Axis, None>)
      if (axes.valid) {
        impl_.template emplace<std::unique_ptr<Axis>>(std::make_unique<Axis>())
            ->setup(pb, axes, opt);
        return;
      }
    impl_.template emplace<std::unique_ptr<Dense>>(std::make_unique<Dense>())->setup(pb, opt);
  }

  // Forgets the warm start.
  void reset() {
    visit([](auto& s) { s.reset(); });
  }

  // xref: N columns of NX entries, uref: N-1 columns of NU entries or nullptr for zero.
  // x and u receive the optimal trajectory in the same layout.
  Info solve(const float* x0, const float* xref, const float* uref, float* x, float* u) {
    Info info;
    // With a NaN or infinite value in the input, for example from a sensor, x and u stay as they are.
    if (!finite<NX>(x0) || !finite<N * NX>(xref) || (uref && !finite<(N - 1) * NU>(uref))) {
      info.status = Status::kMaxIter;
      return info;
    }
    visit([&](auto& s) { info = s.solve(x0, xref, uref, x, u); });
    return info;
  }

  // Optional: solves for a prediction of the next instance, so that the next call of solve() is
  // warm started and finds its data in the caches. Meant for the time before the control loop
  // starts, which avoids a slow first step, and for idle time between two steps.
  Info prepare(const float* x0, const float* xref, const float* uref) {
    float x[N * NX], u[(N - 1) * NU];
    const Info info = solve(x0, xref, uref, x, u);
    visit([](auto& s) {
      if constexpr (std::is_same_v<std::decay_t<decltype(s)>, Axis>) s.keep_stage();
    });
    return info;
  }

  // Multipliers of the last solve for the input box, the box on x_1..x_{N-1} and the input cone
  // (N-1 columns each). Positive box multipliers belong to upper bounds.
  void duals(float* lam_u, float* lam_x, float* lam_cone) const {
    const_cast<Solver*>(this)->visit([&](auto& s) {
      if constexpr (std::is_same_v<std::decay_t<decltype(s)>, Cone>) s.duals(lam_u, lam_x, lam_cone);
      else s.duals(lam_u, lam_x);
    });
  }

 private:
  template <int K>
  static bool finite(const float* v) {
    int count = 0;  // the compiler vectorizes this, unlike an early exit
    for (int i = 0; i < K; i++) count += std::isfinite(v[i]);
    return count == K;
  }

  template <class Fn>
  AMPC_INLINE void visit(Fn&& fn) {
    if constexpr (!std::is_same_v<Cone, None>)
      if (auto* p = std::get_if<std::unique_ptr<Cone>>(&impl_)) return fn(**p);
    if constexpr (!std::is_same_v<Axis, None>)
      if (auto* p = std::get_if<std::unique_ptr<Axis>>(&impl_)) return fn(**p);
    if (auto* p = std::get_if<std::unique_ptr<Dense>>(&impl_)) return fn(**p);
    throw std::logic_error("ampc: solver used before setup");
  }

  struct Tag1 {};
  struct Tag2 {};
  std::variant<std::monostate, std::unique_ptr<Dense>,
               std::conditional_t<std::is_same_v<Axis, None>, Tag1, std::unique_ptr<Axis>>,
               std::conditional_t<std::is_same_v<Cone, None>, Tag2, std::unique_ptr<Cone>>>
      impl_;
};

}  // namespace ampc
