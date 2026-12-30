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

/* Definitions of the kernels (core.c): memory, threads, sparse rows, the Cholesky factor, the row functions. */
#ifndef RADOPT_CORE_H
#define RADOPT_CORE_H
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef int64_t i64;
typedef int32_t i32;
typedef void (*gemm_t)(const char*, const char*, const int*, const int*, const int*, const double*, const double*, const int*, const double*,
                       const int*, const double*, double*, const int*);
typedef void (*potrf_t)(const char*, const int*, double*, const int*, int*);
typedef void (*trtri_t)(const char*, const char*, const int*, double*, const int*, int*);
typedef void (*spotrf_t)(const char*, const int*, float*, const int*, int*);
typedef void (*strtri_t)(const char*, const char*, const int*, float*, const int*, int*);

static inline double* dnew(i64 n) { return (double*)aligned_alloc(64, ((size_t)(n > 0 ? n : 1) * 8 + 63) / 64 * 64); }
static inline float* fnew(i64 n) { return (float*)aligned_alloc(64, ((size_t)(n > 0 ? n : 1) * 4 + 63) / 64 * 64); }
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))


/* All parallel regions have the same number of threads (ra_threads; the runtime ends and restarts threads when a team changes
   its size) or run on the calling thread when the work is small. */
static inline int threads_for(double work) { return work < 1.0e5 ? 1 : omp_get_max_threads(); }
#define BARRIER _Pragma("omp barrier")
#define SINGLE _Pragma("omp single")
/* part t of k of n elements, whole cache lines */
static inline i64 cut_(i64 n, int t, int k) { return t >= k ? n : n * t / k / 16 * 16; }


/* a sparse matrix by rows */
typedef struct { i64 m, n; const i64* ptr; const i32* idx; const double* val; } csr_t;

/* rows [*lo, *hi) of thread t of nt, balanced by entries */
static inline void share(const csr_t* M, int nt, int t, i64* lo, i64* hi) {
    double total = (double)M->ptr[M->m] + 2.0 * M->m;
    i64 r[2];
    for (int e = 0; e < 2; ++e) {
        double want = total * (t + e) / nt;
        i64 a = 0, b = M->m;
        while (a < b) { i64 c = (a + b) / 2; if ((double)M->ptr[c] + 2.0 * c < want) a = c + 1; else b = c; }
        r[e] = t + e == nt ? M->m : a;
    }
    *lo = r[0]; *hi = r[1];
}
static inline double row_dot(const csr_t* M, i64 i, const double* x) {
    double s = 0.0;
    const i64 e = M->ptr[i + 1];
    const i32* c = M->idx; const double* v = M->val;
#pragma omp simd reduction(+ : s)
    for (i64 k = M->ptr[i]; k < e; ++k) s += v[k] * x[c[k]];
    return s;
}

/* a Cholesky factor (kept by the caller) with the inverses of its diagonal blocks */
#define SB 256
typedef struct { i64 q; const double* L; float* F; double* Di; float* Fi; int single; } chol_t;
/* one thread's part of a solve in place; called by every thread of a team (tmp: SB shared elements) */
void solve64(const chol_t* h, double* y, double* tmp, int t, int k);
void solve32(const chol_t* h, float* y, float* tmp, int t, int k);
/* the second half: L'x = y */
void backward64(const chol_t* h, double* y, double* tmp, int t, int k);
void backward32(const chol_t* h, float* y, float* tmp, int t, int k);
/* one thread's part of out += H x, H given by rows or (Hd != NULL) as a dense lower triangle by columns; priv: q elements per
   thread.  out is complete after a barrier; x must be complete before */
void symmetric_add(const csr_t* H, const double* Hd, i64 q, const double* x, double* out, double* priv, int t, int k);
/* row functions: convex piecewise quadratic, slope G + S r on each segment;
   row i has the breakpoints b[p .. e) (p = ptr[i], e = ptr[i + 1]) and e - p + 1 segments from p + i on */
typedef struct { i64 m; const i64* ptr; const double *b, *G, *S, *lo, *hi; } pwq_t;
static inline double pwq_prox(const pwq_t* f, i64 i, double v, double s, int* seg, int* kink) {
    const i64 p = f->ptr[i]; const int K = (int)(f->ptr[i + 1] - p);
    const double *b = f->b + p, *g = f->G + p + i, *q = f->S + p + i;
    const double sv = s * v;
    double x = (sv - g[0]) / (q[0] + s);
    *seg = 0; *kink = 0;
    for (int k = 0; k < K; ++k) {
        if (x < b[k]) break;
        x = (sv - g[k + 1]) / (q[k + 1] + s); *seg = k + 1;
        if (x < b[k]) { x = b[k]; *kink = 1; break; }
    }
    if (x <= f->lo[i] || x >= f->hi[i]) *kink = 1;
    return fmin(fmax(x, f->lo[i]), f->hi[i]);
}
/* groups of rows, end to end: budgets {z <= cap, sum vol (z - t)_+ <= L} max-type goals c max(0, max_i e_i),
   e = sg (r - b), and spans (span.h) */
typedef struct { i64 ng; const i64* ptr; const i64* idx; const double *vol, *t, *cap, *L; } bud_t;
typedef struct { i64 ng; const i64* ptr; const i64* idx; const double *sg, *b, *c; } max_t_;
typedef struct { i64 ng; const i64* ptr; const i64* idx; const double *sg, *b, *c, *least, *most; } span_t;
#endif
