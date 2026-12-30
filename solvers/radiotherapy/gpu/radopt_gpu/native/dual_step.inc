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

/* The dual half of a step: the prox of the row functions (pwq_dual), of the budget groups (budget_eval, budget_dual), of the max-type
   groups (maxg_eval, maxg_dual) and of the spans (span_dual).  Included by loop.cu. */
#define BD 512
#include "row_functions.h"
#include "span.h"

/* the groups with the function of span.h; they have some tens of rows each: one thread per group */
typedef struct { int ng; const long long *ptr, *idx; const double *sg, *b, *c, *least, *most; } spans_t;
__global__ void span_dual(const spans_t G, double* th, const double* w, const double* sdr, const double* sig, double* z, double* yt) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= G.ng) return;
    const long long a = G.ptr[g], n = G.ptr[g + 1] - a - 1, *idx = G.idx + a;
    th[g] = span_prox(n, (const int64_t*)idx, G.sg + a, G.b + a, G.c[g], G.least[g], G.most[g], w, sdr, sig, z);
    for (long long k = 0; k <= n; ++k) { const long long i = idx[k]; yt[i] = w[i] - sdr[i] * z[i]; }
}

__global__ void pwq_dual(const int n, const fun_t f, const double* y, const double* vt, const double* v0, const double* sw, const double* sdr, const double* sig,
                         double* w, double* z, double* yt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double wi = __dadd_rn(y[i], __dmul_rn(sw[i], __dsub_rn(__dmul_rn(2.0, vt[i]), v0[i])));
    double r = prox_row(f, i, wi / sdr[i], sig[i], NULL);
    w[i] = wi; z[i] = r; yt[i] = __dsub_rn(wi, __dmul_rn(sdr[i], r));
}
/* the prox with unit weight at v; yt = v - z */
__global__ void pwq_prox(const int n, const fun_t f, const double* v, double* w, double* z, double* yt, double* curv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double c, r = prox_row(f, i, v[i], 1.0, &c);
    w[i] = v[i]; z[i] = r; yt[i] = v[i] - r;
    if (curv) curv[i] = c;
}

/* A group takes two launches.  The first pass over its rows (*_eval) runs over the whole device, a thread per row: it
   forms the quotients of the row (kept in the scratch arrays sc, sc2, indexed by the row), the two sums of the group
   equation at the starting multiplier by blocks, and writes the result that multiplier gives.  The second launch
   (*_dual, one block per group) adds the block sums and tests the multiplier; only when it is not accepted do the
   threads of that block make further passes over the rows, each again writing the result of its multiplier.
   In a large group such a pass is slow, so there the multiplier takes one Newton step first (*_newton, one thread per group) and
   the device-wide pass is repeated; that is enough most of the time. */

/* f(r) = c max(0, max_i s_i (r_i - b_i)):  r_i = a_i - (e_i - th)_+ / s_i, e = s (a - b), th >= 0 the root of
   sum_i wt_i (e_i - th)_+ = c (0 if the sum at 0 is at most c), wt = sig / s^2 */
/* the first pass of all max-type groups over the whole device: a block is BE consecutive rows of one group (table bk0,
   bk1, bg); it leaves the two sums of its rows in part and the result of the starting multiplier in z, yt */
#define BE 256
extern "C" __global__ void maxg_eval(const long long* bk0, const long long* bk1, const int* bg, const long long* idx, const double* sg,
                                     const double* b, const double* th_io, const double* w, const double* sdr, const double* sig,
                                     double* z, double* yt, double* sc, double* sc2, double* part) {
    __shared__ double sa[BE], sb[BE];
    int blk = blockIdx.x, tid = threadIdx.x;
    long long k = bk0[blk] + tid;
    double a = 0.0, bb = 0.0;
    if (k < bk1[blk]) {
        long long i = idx[k];
        double th = th_io[bg[blk]];
        double s = sg[k];
        double av = w[i] / sdr[i], wt = sig[i] / (s * s);
        sc[i] = av; sc2[i] = wt;
        double e = s * (av - b[k]);
        double ex = e - th;
        if (ex > 0.0) { a = wt * ex; bb = wt; }
        double r = av - fmax(e - th, 0.0) / s;
        z[i] = r; yt[i] = w[i] - sdr[i] * r;
    }
    sa[tid] = a; sb[tid] = bb;
    __syncthreads();
    for (int h = BE / 2; h > 0; h >>= 1) {
        if (tid < h) { sa[tid] += sa[tid + h]; sb[tid] += sb[tid + h]; }
        __syncthreads();
    }
    if (tid == 0) { part[2 * blk] = sa[0]; part[2 * blk + 1] = sb[0]; }
}

/* one Newton step of every multiplier from the block sums of the first pass; a multiplier that is accepted stays */
extern "C" __global__ void maxg_newton(int ng, const double* c, double* th_io, const long long* gptr, const double* part) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= ng) return;
    double hv = 0.0, sl = 0.0, th = th_io[g];
    for (long long p = gptr[g]; p < gptr[g + 1]; ++p) { hv += part[2 * p]; sl += part[2 * p + 1]; }
    if (fabs(hv - c[g]) <= 1e-12 * c[g] || (th == 0.0 && hv <= c[g])) return;
    th_io[g] = sl > 0.0 ? fmax(th + (hv - c[g]) / sl, 0.0) : 0.0;
}
extern "C" __global__ void budget_newton(int ng, const double* L, double* lam_io, const long long* gptr, const double* part) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= ng) return;
    double gv = 0.0, sl = 0.0, lam = lam_io[g];
    for (long long p = gptr[g]; p < gptr[g + 1]; ++p) { gv += part[2 * p]; sl += part[2 * p + 1]; }
    if (fabs(gv - L[g]) <= 1e-12 * L[g] || (lam == 0.0 && gv <= L[g]) || !(sl > 0.0)) return;
    lam_io[g] = fmax(lam + (gv - L[g]) / sl, 0.0);
}

/* one block per group: the sums of the first pass from part (the blocks gptr[g] .. gptr[g + 1] of maxg_eval), the test,
   and further passes over the rows only if the starting multiplier is not accepted */
extern "C" __global__ void maxg_dual(const long long* ptr, const long long* idx, const double* sg, const double* b, const double* c,
                                     double* th_io, const double* w, const double* sdr, const double* sig, double* z, double* yt,
                                     int* nit, const int maxit, double* sc, double* sc2, const long long* gptr, const double* part) {
    __shared__ double sa[BD], sb[BD];
    __shared__ double th_s;
    __shared__ int stop;
    int g = blockIdx.x, tid = threadIdx.x;
    long long k0 = ptr[g], k1 = ptr[g + 1];
    double cg = c[g];
    if (tid == 0) { th_s = th_io[g]; stop = 0; }
    __syncthreads();
    int it = 0;
    for (; it < maxit; ++it) {
        double th = th_s, a = 0.0, bb = 0.0;
        if (it == 0) for (long long p = gptr[g] + tid; p < gptr[g + 1]; p += BD) { a += part[2 * p]; bb += part[2 * p + 1]; }
        else for (long long k = k0 + tid; k < k1; k += BD) {
            long long i = idx[k];
            double s = sg[k], av = sc[i], wt = sc2[i];
            double e = s * (av - b[k]);
            double ex = e - th;
            if (ex > 0.0) { a += wt * ex; bb += wt; }
            double r = av - fmax(e - th, 0.0) / s;
            z[i] = r; yt[i] = w[i] - sdr[i] * r;
        }
        sa[tid] = a; sb[tid] = bb;
        __syncthreads();
        for (int h = BD / 2; h > 0; h >>= 1) {
            if (tid < h) { sa[tid] += sa[tid + h]; sb[tid] += sb[tid + h]; }
            __syncthreads();
        }
        if (tid == 0) {
            double hv = sa[0], sl = sb[0];
            double tn = sl > 0.0 ? fmax(th + (hv - cg) / fmax(sl, 1e-300), 0.0) : 0.0;
            if (fabs(hv - cg) <= 1e-12 * cg || (th == 0.0 && hv <= cg) || fabs(tn - th) <= 4e-16 * fabs(th)) stop = 1;
            else th_s = tn;
        }
        __syncthreads();
        if (stop) break;
    }
    if (!stop) {                             /* the limit of passes: the result of the last multiplier, not evaluated */
        double th = th_s;
        for (long long k = k0 + tid; k < k1; k += BD) {
            long long i = idx[k];
            double s = sg[k];
            double av = sc[i];
            double e = s * (av - b[k]);
            double r = av - fmax(e - th, 0.0) / s;
            z[i] = r; yt[i] = w[i] - sdr[i] * r;
        }
    }
    if (tid == 0) { th_io[g] = th_s; nit[g] = it + 1; }
}

/* (the projection in a diagonal metric, the shift of row k is lam * vsh_k with vsh_k = vol_k / relative weight;
   vsh = vol gives the Euclidean projection below, operation for operation)
   projection onto {r <= cap, sum_i vol_i (r_i - t)_+ <= L}:  z_i = min(cap, max(t, a_i - lam vol_i)) where a_i > t
   (min(cap, a_i) otherwise), lam >= 0 the root of g(lam) = sum vol (z - t)_+ = L, lam = 0 if g(0) <= L */
extern "C" __global__ void budget_eval(const long long* bk0, const long long* bk1, const int* bg, const long long* idx, const double* vol, const double* vsh,
                                       const double* t, const double* cap, const double* lam_io, const double* w, const double* sdr,
                                       double* z, double* yt, double* sc, double* part) {
    __shared__ double sa[BE], sb[BE];
    int blk = blockIdx.x, tid = threadIdx.x;
    long long k = bk0[blk] + tid;
    double a = 0.0, bb = 0.0;
    if (k < bk1[blk]) {
        long long i = idx[k];
        double lam = lam_io[bg[blk]];
        double v = w[i] / sdr[i], vo = vol[k], tt = t[k], cp_ = cap[k];
        sc[i] = v;
        double ww = v - lam * vsh[k];
        double zz = fmin(cp_, v > tt ? fmax(tt, ww) : v);
        a = vo * fmax(zz - tt, 0.0);
        if (v > tt && ww > tt && ww < cp_) bb = vo * vsh[k];
        z[i] = zz; yt[i] = w[i] - sdr[i] * zz;
    }
    sa[tid] = a; sb[tid] = bb;
    __syncthreads();
    for (int h = BE / 2; h > 0; h >>= 1) {
        if (tid < h) { sa[tid] += sa[tid + h]; sb[tid] += sb[tid + h]; }
        __syncthreads();
    }
    if (tid == 0) { part[2 * blk] = sa[0]; part[2 * blk + 1] = sb[0]; }
}

extern "C" __global__ void budget_dual(const long long* ptr, const long long* idx, const double* vol, const double* vsh, const double* t, const double* cap,
                                       const double* L, double* lam_io, const double* w, const double* sdr, double* z, double* yt,
                                       int* nit, const int maxit, double* sc, const long long* gptr, const double* part) {
    __shared__ double sa[BD], sb[BD];
    __shared__ double lam_s;
    __shared__ int stop, need;
    int g = blockIdx.x, tid = threadIdx.x;
    long long k0 = ptr[g], k1 = ptr[g + 1];
    double Lg = L[g];
    if (tid == 0) { lam_s = lam_io[g]; stop = 0; need = 0; }
    __syncthreads();
    double lo = 0.0, hi = 0.0;               /* the bracket, kept by thread 0 */
    int left = 0, hi_set = 0, it = 0;
    for (; it < maxit; ++it) {
        double lam = lam_s, a = 0.0, bb = 0.0;
        if (it == 0) for (long long p = gptr[g] + tid; p < gptr[g + 1]; p += BD) { a += part[2 * p]; bb += part[2 * p + 1]; }
        else for (long long k = k0 + tid; k < k1; k += BD) {
            long long i = idx[k];
            double v = sc[i], vo = vol[k], tt = t[k], cp_ = cap[k];
            double ww = v - lam * vsh[k];
            double zz = fmin(cp_, v > tt ? fmax(tt, ww) : v);
            a += vo * fmax(zz - tt, 0.0);
            if (v > tt && ww > tt && ww < cp_) bb += vo * vsh[k];
            z[i] = zz; yt[i] = w[i] - sdr[i] * zz;
        }
        sa[tid] = a; sb[tid] = bb;
        __syncthreads();
        for (int h = BD / 2; h > 0; h >>= 1) {
            if (tid < h) { sa[tid] += sa[tid + h]; sb[tid] += sb[tid + h]; }
            __syncthreads();
        }
        if (tid == 0) {
            double gv = sa[0], sl = sb[0];
            int over = gv > Lg;
            if (over) { lo = lam; left = 1; }
            else { hi = hi_set ? fmin(hi, lam) : lam; hi_set = 1; }
            if (fabs(gv - Lg) <= 1e-12 * Lg || (lam == 0.0 && !over) || (left && hi_set && hi - lo <= 1e-15 * hi)) stop = 1;
            else {
                double ln = lam + (gv - Lg) / (sl > 0.0 ? sl : 1.0);
                int bad = (sl <= 0.0) || !(ln > lo) || (hi_set && !(ln < hi));
                if (bad && !hi_set) need = 1;            /* the upper end of the bracket: g vanishes at max_i (a_i - t) / vol_i */
                else lam_s = bad ? (left ? 0.5 * (lo + hi) : 0.0) : ln;
            }
        }
        __syncthreads();
        if (stop) break;
        if (need) {
            double mx = 0.0;
            for (long long k = k0 + tid; k < k1; k += BD) mx = fmax(mx, (sc[idx[k]] - t[k]) / vsh[k]);
            sa[tid] = mx;
            __syncthreads();
            for (int h = BD / 2; h > 0; h >>= 1) {
                if (tid < h) sa[tid] = fmax(sa[tid], sa[tid + h]);
                __syncthreads();
            }
            if (tid == 0) { hi = sa[0]; hi_set = 1; lam_s = left ? 0.5 * (lo + hi) : 0.0; need = 0; }
            __syncthreads();
        }
    }
    if (!stop) {                             /* the limit of passes: the result of the last multiplier, not evaluated */
        double lam = lam_s;
        for (long long k = k0 + tid; k < k1; k += BD) {
            long long i = idx[k];
            double v = sc[i], tt = t[k];
            double r = fmin(cap[k], v > tt ? fmax(tt, v - lam * vsh[k]) : v);
            z[i] = r; yt[i] = w[i] - sdr[i] * r;
        }
    }
    if (tid == 0) { lam_io[g] = lam_s; nit[g] = it + 1; }
}
