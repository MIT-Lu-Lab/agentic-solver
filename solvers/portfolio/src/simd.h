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

#define APS_PRAGMA(x) _Pragma(#x)
#define SIMD APS_PRAGMA(omp simd)
#define SIMD_R(...) APS_PRAGMA(omp simd __VA_ARGS__)

// pow with glibc's vector variants (libmvec, 4 ulp), which GCC calls from SIMD loops; other
// compilers fall back to scalar calls. Never used in the certificates, which rely on std::pow.
#pragma omp declare simd notinbranch
extern "C" double aps_simd_pow(double, double) noexcept __asm__("pow");
inline double simd_pow(double x, double y) { return aps_simd_pow(x, y); }
