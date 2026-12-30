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

/* The row weights at a restart (GramPDHG.new_weights and factor in gram_pdhg.py) and the norms that decide about it: a thread per
   row.  All arrays are on the device and stay with the caller, except the results out[]. */
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "row_functions.h"

static void fail(int e, int line) {
    fprintf(stderr, "radopt_gpu: CUDA error %d at weights.cu:%d%s\n", e, line, e == (int)cudaErrorMemoryAllocation ? " (out of device memory)" : "");
    abort();
}
#define CK(x) do { int e_ = (int)(x); if (e_) fail(e_, __LINE__); } while (0)
#define TPB 256
#define GRID(n) (((n) + TPB - 1) / TPB)
#define THREAD (blockIdx.x * TPB + threadIdx.x)

/* rows of a budget group are at a kink where the projection clamps them, rows of a max-type group or a span where they carry a multiplier,
   the limit of a span while its multiplier th is below the weight c; a = w / sdr is the argument of the prox */
__global__ void w_budget(int n, const long long* idx, const double* t, const double* cap, const double* w, const double* sdr, const double* z, signed char* group) {
    int k = THREAD;
    if (k >= n) return;
    long long i = idx[k];
    group[i] = z[i] >= cap[k] || (w[i] / sdr[i] > t[k] && z[i] <= t[k]) ? 2 : 0;
}
__global__ void w_max(int n, const long long* idx, const double* w, const double* sdr, const double* z, signed char* group) {
    int k = THREAD;
    if (k >= n) return;
    long long i = idx[k];
    group[i] = w[i] / sdr[i] != z[i] ? 2 : 0;
}
__global__ void w_limit(int ng, const long long* ptr, const long long* idx, const double* c, const double* th, signed char* group) {
    int g = THREAD;
    if (g < ng) group[idx[ptr[g + 1] - 1]] = th[g] > 0.0 && th[g] < c[g] ? 2 : 0;
}

typedef struct { double om, lo, hi, flip, most, share; } rule_t;      /* the scale omega and the constants of gram_pdhg.py */
typedef struct { signed char *seen, *cls; double *nflip, *curv, *b0, *y0; signed char* cls0; } state_t;

/* The weight of a row from its class (0 linear piece, 1 quadratic piece, 2 kink, bound or equation) at the prox point of the last step.
   A change of class is applied when two restarts in a row agree on it.  A row that has moved since the last restart gets the secant
   slope of its function instead, in part share.  prop: the weight is a fixed multiple of omega.  group: the class of the rows in
   groups, -1 for others; hold: rows that keep the weight omega (NULL: none); fixed: rows without a secant weight */
__global__ void w_weights(int m, const fun_t f, const double* w, const double* sdr, const double* sig, const double* z, const double* dr, const double* y, const double* s,
                          const signed char* group, const signed char* hold, const signed char* fixed, rule_t c, int first, state_t st, double* wnew, signed char* prop) {
    int i = THREAD;
    if (i >= m) return;
    const double llo = log(c.lo), lhi = log(c.hi);
    double cv;
    prox_row(f, i, w[i] / sdr[i], sig[i], &cv);
    signed char k = group[i] >= 0 ? group[i] : (cv < 0.0 ? 2 : (cv > 0.0 ? 1 : 0));
    bool change = (first || k == st.seen[i]) && k != st.cls[i];
    if (!first && change) st.nflip[i] += 1.0;
    if (change) st.cls[i] = k;
    if (k == 1) st.curv[i] = cv / (dr[i] * dr[i]);
    st.seen[i] = k;
    const signed char cl = st.cls[i];
    double L = llo;
    if (cl == 2) L = lhi;
    else if (cl == 1) L = fmin(fmax(log(st.curv[i] / c.om), llo), lhi);
    double nw = fmin(c.om * exp(pow(c.flip, st.nflip[i]) * L), c.most);
    signed char p = nw < c.most && (cl != 1 || L <= llo || L >= lhi);
    if (hold && hold[i]) { nw = c.om; p = 1; }
    double b = dr[i] * z[i];
    if (!first && !fixed[i]) {
        double db = fabs(b - st.b0[i]), dy = fabs(y[i] - st.y0[i]);
        if (db > 1e-10 * (1.0 + fabs(b)) || dy > 1e-10 * (1.0 + fabs(y[i]))) {
            double sec = c.om * fmin(fmax(db > 0.0 ? dy / fmax(db, 1e-300) / c.om : INFINITY, c.lo), c.hi);
            if (k != st.cls0[i] || fabs(log(sec / nw)) > 1e-3) { nw = exp((1.0 - c.share) * log(s[i]) + c.share * log(sec)); p = 0; }
        }
    }
    st.b0[i] = b; st.y0[i] = y[i]; st.cls0[i] = k;
    wnew[i] = nw; prop[i] = p;
}

/* the split s = a + om b of the weights (b: rows with prop, in units of om); a row close to its old weight keeps it */
__global__ void w_split(int m, const double* wt, const signed char* prop, double om, double lazy, int first, double* a, double* b, double* s) {
    int i = THREAD;
    if (i >= m) return;
    double old = a[i] + om * b[i];
    if (!first && fabs(log(wt[i] / old)) <= lazy) { s[i] = old; return; }
    a[i] = prop[i] ? 0.0 : wt[i]; b[i] = prop[i] ? wt[i] / om : 0.0;
    s[i] = a[i] + om * b[i];
}
/* d = v - old with changes at the rounding level set to zero, old += d, for two pairs; the number of rows with a change in either, in
   the first and in the second */
__device__ static double change(double v, double* old) {
    double d = v - *old;
    if (fabs(d) <= 1e-9 * fmax(v, *old)) d = 0.0;
    *old += d;
    return d;
}
__global__ void w_change(int n, const double* va, const double* vb, double* a, double* b, double* da, double* db, int* count) {
    int i = THREAD;
    if (i >= n) return;
    da[i] = change(va[i], a + i); db[i] = change(vb[i], b + i);
    if (da[i] != 0.0 || db[i] != 0.0) atomicAdd(count, 1);
    if (da[i] != 0.0) atomicAdd(count + 1, 1);
    if (db[i] != 0.0) atomicAdd(count + 2, 1);
}

/* per block: max |log(a / s)|, sum s (v - v0)^2, sum (y - y0)^2 / s */
#define TREE(a, op) for (int h_ = TPB / 2; h_ > 0; h_ >>= 1) { if (tid < h_) a[tid] = op(a[tid], a[tid + h_]); __syncthreads(); }
#define ADD(x, y) ((x) + (y))
__global__ void w_moves(int m, const double* a, const double* s, const double* v, const double* v0, const double* y, const double* y0, double* part) {
    __shared__ double r0[TPB], r1[TPB], r2[TPB];
    const int tid = threadIdx.x, i = THREAD;
    double x0 = 0.0, x1 = 0.0, x2 = 0.0;
    if (i < m) {
        if (a) x0 = fabs(log(a[i] / s[i]));
        if (v) { double d = v[i] - v0[i]; x1 = s[i] * d * d; }
        if (y) { double d = y[i] - y0[i]; x2 = d * d / s[i]; }
    }
    r0[tid] = x0; r1[tid] = x1; r2[tid] = x2;
    __syncthreads();
    TREE(r0, fmax) TREE(r1, ADD) TREE(r2, ADD)
    if (tid == 0) { double* o = part + 3 * (long long)blockIdx.x; o[0] = r0[0]; o[1] = r1[0]; o[2] = r2[0]; }
}
/* per block: the sum of s (dr z - v)^2, the squared fixed-point residual */
__global__ void w_residual(int m, const double* s, const double* dr, const double* z, const double* v, double* part) {
    __shared__ double r0[TPB];
    const int tid = threadIdx.x, i = THREAD;
    double x = 0.0;
    if (i < m) { double d = dr[i] * z[i] - v[i]; x = s[i] * d * d; }
    r0[tid] = x;
    __syncthreads();
    TREE(r0, ADD)
    if (tid == 0) part[blockIdx.x] = r0[0];
}

/* S = H + Gf + om Gp */
__global__ void w_assemble(long long n, const double* H, const double* Gf, const double* Gp, double om, double* S) {
    long long i = blockIdx.x * (long long)TPB + threadIdx.x;
    if (i < n) S[i] = H[i] + Gf[i] + om * Gp[i];
}

/* results of a reduction by blocks, in host memory */
static const double* fetch(const double* part, int n) {
    static double* host = NULL; static int size = 0;
    CK(cudaGetLastError());
    if (n > size) { if (host) CK(cudaFreeHost(host)); size = 2 * n; CK(cudaMallocHost(&host, size * sizeof(double))); }
    CK(cudaMemcpy(host, part, n * sizeof(double), cudaMemcpyDeviceToHost));
    return host;
}

extern "C" {
/* the weights wnew and prop at a restart; tables: the arrays of fun_t; state: those of state_t; rule: those of rule_t; first: the first
   restart; nb, nx: the number of rows in budget groups (0 as long as they are held) and in max-type groups */
void rw_weights(int m, const void* const* tables, const double* w, const double* sdr, const double* sig, const double* z, const double* dr, const double* y, const double* s,
                int nb, const long long* bidx, const double* t, const double* cap, int nx, const long long* xidx, int ns, int nsr,
                const long long* sptr, const long long* sidx, const double* sc, const double* sth, signed char* group, const signed char* hold,
                const signed char* fixed, const double* rule, int first, void* const* state, double* wnew, signed char* prop) {
    const fun_t f = {(const long long*)tables[0], (const double*)tables[1], (const double*)tables[2], (const double*)tables[3], (const double*)tables[4], (const double*)tables[5]};
    const state_t st = {(signed char*)state[0], (signed char*)state[1], (double*)state[2], (double*)state[3], (double*)state[4], (double*)state[5], (signed char*)state[6]};
    const rule_t c = {rule[0], rule[1], rule[2], rule[3], rule[4], rule[5]};
    if (nb) w_budget<<<GRID(nb), TPB>>>(nb, bidx, t, cap, w, sdr, z, group);
    if (nx) w_max<<<GRID(nx), TPB>>>(nx, xidx, w, sdr, z, group);
    if (ns) { w_max<<<GRID(nsr), TPB>>>(nsr, sidx, w, sdr, z, group); w_limit<<<GRID(ns), TPB>>>(ns, sptr, sidx, sc, sth, group); }
    w_weights<<<GRID(m), TPB>>>(m, f, w, sdr, sig, z, dr, y, s, group, hold, fixed, c, first, st, wnew, prop);
    CK(cudaGetLastError());
}
void rw_split(int m, const double* wt, const signed char* prop, double om, double lazy, int first, double* a, double* b, double* s) {
    w_split<<<GRID(m), TPB>>>(m, wt, prop, om, lazy, first, a, b, s);
    CK(cudaGetLastError());
}
void rw_change(int n, const double* va, const double* vb, double* a, double* b, double* da, double* db, int* count, int* out) {
    CK(cudaMemsetAsync(count, 0, 3 * sizeof(int)));
    w_change<<<GRID(n), TPB>>>(n, va, vb, a, b, da, db, count);
    CK(cudaGetLastError());
    CK(cudaMemcpy(out, count, 3 * sizeof(int), cudaMemcpyDeviceToHost));
}
/* out: max |log(a / s)|, |sqrt(s) (v - v0)|, |(y - y0) / sqrt(s)|; a or v and y may be NULL; part: 3 doubles for every 256 rows */
void rw_moves(int m, const double* a, const double* s, const double* v, const double* v0, const double* y, const double* y0, double* part, double* out) {
    w_moves<<<GRID(m), TPB>>>(m, a, s, v, v0, y, y0, part);
    const double* p = fetch(part, 3 * GRID(m));
    out[0] = out[1] = out[2] = 0.0;
    for (int b = 0; b < GRID(m); ++b) { out[0] = fmax(out[0], p[3 * b]); out[1] += p[3 * b + 1]; out[2] += p[3 * b + 2]; }
    out[1] = sqrt(out[1]); out[2] = sqrt(out[2]);
}
double rw_residual(int m, const double* s, const double* dr, const double* z, const double* v, double* part) {
    w_residual<<<GRID(m), TPB>>>(m, s, dr, z, v, part);
    const double* p = fetch(part, GRID(m));
    double r = 0.0;
    for (int b = 0; b < GRID(m); ++b) r += p[b];
    return sqrt(r);
}
void rw_assemble(int q, const double* H, const double* Gf, const double* Gp, double om, double* S) {
    const long long n = (long long)q * q;
    w_assemble<<<(unsigned)GRID(n), TPB>>>(n, H, Gf, Gp, om, S);
    CK(cudaGetLastError());
}
}
