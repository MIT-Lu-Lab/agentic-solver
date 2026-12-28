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

#pragma once
#include "aps.h"

// Dual Newton method for one free period (T = 1, no target) with kappa * D > 0.
// `dual` (may be null) holds nf + 2 multipliers (net, factors, gross): the starting point unless
// all zero, overwritten on success. Returns false, leaving everything but *res untouched, if the
// method does not apply or did not reach the tolerances; the interior-point method then takes over.
bool dual_solve(const aps_problem &P, const aps_options &O, double *dual, double *w, aps_result *res);
