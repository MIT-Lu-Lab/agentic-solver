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

/* The prox of a span, for the GPU and the CPU package:  f(r) = c max(0, hi - lo - l),  hi = max(least, max_i e_i),  lo = min(most, min_i e_i),
   e = sg (r - b)  over the members of the group (the rows idx[0 .. n)) and l the e of its last row idx[n].

   With the multiplier th of the difference (0 <= th <= c) hi comes down until  sum wt (e - hi)_+ = th  or to `least`, lo goes up until
   sum wt (lo - e)_+ = th  or to `most`, and l moves to  l + th / wt;  wt = sig / sg^2.  hi - lo - l - th / wt is a convex decreasing
   function of th, and Newton's method on it from th = 0 is monotone and ends at the root after a few passes. */
#pragma once
#include <math.h>
#include <stdint.h>

#ifdef __CUDACC__
#define SPAN_FN static __device__
#else
#define SPAN_FN static
#endif

/* z = argmin f(r) + sum sig (r - a)^2 / 2  on the rows of the group, a = w / sdr (sdr NULL: w), sig NULL: 1; returns th */
SPAN_FN double span_prox(int64_t n, const int64_t* idx, const double* sg, const double* b, double c, double least, double most, const double* w,
                         const double* sdr, const double* sig, double* z) {
#define ARG(i) (sdr ? w[idx[i]] / sdr[idx[i]] : w[idx[i]])
#define VALUE(i) (sg[i] * (ARG(i) - b[i]))
#define WEIGHT(i) ((sig ? sig[idx[i]] : 1.0) / (sg[i] * sg[i]))
    const double l = VALUE(n), wl = WEIGHT(n);
    double hi = least, lo = most, th = 0.0;
    for (int64_t i = 0; i <= n; ++i) z[idx[i]] = ARG(i);
    for (int64_t i = 0; i < n; ++i) { const double e = VALUE(i); hi = fmax(hi, e); lo = fmin(lo, e); }
    if (hi - lo <= l) return 0.0;
    for (int it = 0; it < 60; ++it) {
        double wa = 0.0, sa = 0.0, wb = 0.0, sb = 0.0;                         /* relative to the levels, to keep the digits */
        for (int64_t i = 0; i < n; ++i) {
            const double e = VALUE(i), wt = WEIGHT(i);
            if (e >= hi) { wa += wt; sa += wt * (e - hi); }
            if (e <= lo) { wb += wt; sb += wt * (lo - e); }
        }
        double pa = wa > 0.0 ? hi + (sa - th) / wa : least, pb = wb > 0.0 ? lo - (sb - th) / wb : most;          /* the levels at th */
        const double da = pa > least ? 1.0 / wa : 0.0, db = pb < most ? 1.0 / wb : 0.0;                          /* and their slopes */
        pa = fmax(pa, least); pb = fmin(pb, most);
        const double t = fmin(th + (pa - pb - l - th / wl) / (da + db + 1.0 / wl), c), h1 = pa - (t - th) * da, l1 = pb + (t - th) * db;
        const int done = fabs(h1 - hi) <= 4e-16 * fabs(hi) && fabs(l1 - lo) <= 4e-16 * fabs(lo);
        hi = h1; lo = l1; th = t;
        if (done) break;
    }
    if (hi < lo) {                                                             /* the limit is negative: all members are equal */
        double wt = 0.0, s = 0.0;
        for (int64_t i = 0; i < n; ++i) { wt += WEIGHT(i); s += WEIGHT(i) * VALUE(i); }
        hi = lo = s / wt; th = fmin(fmax(-wl * l, 0.0), c);
    }
    for (int64_t i = 0; i < n; ++i) { const double e = VALUE(i); z[idx[i]] -= (fmax(e - hi, 0.0) - fmax(lo - e, 0.0)) / sg[i]; }
    z[idx[n]] += th / wl / sg[n];
    return th;
#undef ARG
#undef VALUE
#undef WEIGHT
}
