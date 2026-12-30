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
/* The row functions: row i has the breakpoints t[ptr[i]] .. t[ptr[i + 1] - 1] and between them the slopes G + S r, one more than
   breakpoints, from ptr[i] + i on; its bounds are lo and hi. */
typedef struct { const long long* ptr; const double *t, *G, *S, *lo, *hi; } fun_t;

/* argmin f_i(r) + s / 2 (r - v)^2; curv: the second derivative of f_i there, -1 at a breakpoint or a bound */
__device__ static double prox_row(const fun_t f, int i, double v, double s, double* curv) {
    const long long p = f.ptr[i]; const int n = (int)(f.ptr[i + 1] - p);
    const double *b = f.t + p, *g = f.G + p + i, *sl = f.S + p + i, sv = s * v;
    double x = (sv - g[0]) / (sl[0] + s);
    int k = 0; bool kink = false;
    for (; k < n && x >= b[k]; ++k) {
        x = (sv - g[k + 1]) / (sl[k + 1] + s);
        if (x < b[k]) { x = b[k]; kink = true; break; }
    }
    if (curv) *curv = kink || x <= f.lo[i] || x >= f.hi[i] ? -1.0 : sl[k];
    return fmin(fmax(x, f.lo[i]), f.hi[i]);
}
