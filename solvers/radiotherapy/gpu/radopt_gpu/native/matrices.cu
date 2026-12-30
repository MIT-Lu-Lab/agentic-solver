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

/* The work on the matrices G and Q of a problem for the recovery of its structure (structure.cpp), and the operator of the solver,
   on the device.  Matrices are CSR with 32-bit indices and increasing columns in every row; a thread takes a row.  Sums whose results
   decide something use explicit rounding, without fused operations, so they are those of the CPU version bit for bit. */
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "structure.hpp"

using namespace radopt;

static void fail(int e, int line) {
    fprintf(stderr, "radopt_gpu: CUDA error %d at matrices.cu:%d%s\n", e, line, e == (int)cudaErrorMemoryAllocation ? " (out of device memory)" : "");
    abort();
}
#define CK(x) do { int e_ = (int)(x); if (e_) fail(e_, __LINE__); } while (0)
#define TPB 256
#define GRID(n) (int)(((n) + TPB - 1) / TPB)
#define ROW (blockIdx.x * TPB + threadIdx.x)

typedef struct { const int *p, *i; const double* v; } rows_t;

/* the diagonal of Q; whether a variable has a nonzero off the diagonal in its row or column */
__global__ void m_diagonal(int n, rows_t Q, double* d) {
    int r = ROW;
    if (r >= n) return;
    double x = 0.0;
    for (int k = Q.p[r]; k < Q.p[r + 1]; ++k) if (Q.i[k] == r) x = Q.v[k];
    d[r] = x;
}
__global__ void m_coupled(int n, rows_t Q, char* out) {
    int r = ROW;
    if (r >= n) return;
    int k = Q.p[r];
    while (k < Q.p[r + 1] && (Q.i[k] == r || Q.v[k] == 0.0)) ++k;
    out[r] = k < Q.p[r + 1];                            /* Q is symmetric: the row tells it, and its first such entry is enough */
}
/* the entries in the columns with map >= 0: first their number per row, then (at given) themselves */
__global__ void m_loose(int m, rows_t G, const int* map, int* count, char* rest, const int* at, int* oi, double* ov) {
    int r = ROW;
    if (r >= m || (at && !count[r])) return;
    int c = 0; bool other = false;
    for (int k = G.p[r]; k < G.p[r + 1]; ++k) {
        int j = map[G.i[k]];
        if (j < 0) other = other || G.v[k] != 0.0;
        else { if (at) { oi[at[r] + c] = j; ov[at[r] + c] = G.v[k]; } ++c; }
    }
    if (!at) { count[r] = c; rest[r] = other; }
}
__global__ void m_keys(int m, rows_t G, const char* cols, const char* rows, const double* x1, const double* x2, i64* nz, double* big, double* p1, double* p2) {
    int r = ROW;
    if (r >= m) return;
    i64 c = 0; double a = 0.0, b = 0.0, top = 0.0;
    if (rows[r]) for (int k = G.p[r]; k < G.p[r + 1]; ++k) {
        int j = G.i[k]; double v = G.v[k];
        if (!cols[j] || v == 0.0) continue;
        ++c; a = __dadd_rn(a, __dmul_rn(v, x1[j])); b = __dadd_rn(b, __dmul_rn(v, x2[j])); top = fmax(top, fabs(v));
    }
    nz[r] = c; big[r] = top; p1[r] = a; p2[r] = b;
}
__global__ void m_pairs(int np, rows_t G, const i64* k1, const i64* k2, const double* c1, const double* c2, const char* cols, const double* l, const double* u,
                        double* sup, char* open) {
    int e = ROW;
    if (e >= np) return;
    int a = G.p[k1[e]], b = G.p[k2[e]], ea = G.p[k1[e] + 1], eb = G.p[k2[e] + 1];
    double s1 = 1.0 / c1[e], s2 = 1.0 / c2[e], up = 0.0, dn = 0.0; bool inf = false;
    while (a < ea || b < eb) {
        int ja = a < ea ? G.i[a] : INT_MAX, jb = b < eb ? G.i[b] : INT_MAX, j = ja < jb ? ja : jb;
        double g = 0.0;
        if (ja == j) g = __dadd_rn(g, __dmul_rn(G.v[a++], s1));
        if (jb == j) g = __dadd_rn(g, __dmul_rn(G.v[b++], s2));
        if (!cols[j] || fabs(g) < 1e-12) continue;
        double x = g > 0.0 ? u[j] : l[j];
        if (isinf(x)) inf = true;
        else if (g > 0.0) up = __dadd_rn(up, __dmul_rn(g, x));
        else dn = __dadd_rn(dn, __dmul_rn(g, x));
    }
    sup[e] = __dadd_rn(up, dn); open[e] = inf;
}

/* out = the rows sign[k] G[row[k]] in the columns with map >= 0 */
__global__ void m_dose(int nr, const i64* row, const double* sign, const int* map, rows_t G, const int* at, int* oi, double* ov) {
    int r = ROW;
    if (r >= nr) return;
    int c = at[r];
    for (int k = G.p[row[r]]; k < G.p[row[r] + 1]; ++k) { int j = map[G.i[k]]; if (j >= 0 && G.v[k] != 0.0) { oi[c] = j; ov[c++] = G.v[k] * sign[r]; } }
}
/* the rows of K = T [A; I]: the multiple of a row of A and the entries on u merged by column; count: their number, or (NULL) the rows */
__global__ void m_operator(int m, rows_t T, int nr, rows_t A, int* count, const int* at, int* oi, double* ov) {
    int r = ROW;
    if (r >= m) return;
    int k = T.p[r], end = T.p[r + 1], a = 0, ea = 0, c = count ? 0 : at[r]; double g = 0.0;
    if (k < end && T.i[k] < nr) { a = A.p[T.i[k]]; ea = A.p[T.i[k] + 1]; g = T.v[k++]; }
    const int first = c;
    while (a < ea || k < end) {
        int ja = a < ea ? A.i[a] : INT_MAX, jt = k < end ? T.i[k] - nr : INT_MAX, j = ja < jt ? ja : jt;
        double v = 0.0;
        if (ja == j) v = g * A.v[a++];
        if (jt == j) v += T.v[k++];
        if (!count) { oi[c] = j; ov[c] = v; }
        ++c;
    }
    if (count) count[r] = c - first;
}
__global__ void m_abs_sums(int m, const int* p, const double* v, double* out) {
    int r = ROW;
    if (r >= m) return;
    double s = 0.0;
    for (int k = p[r]; k < p[r + 1]; ++k) s += fabs(v[k]);
    out[r] = s;
}
/* out = diag(dl) M diag(dr); dl NULL: ones */
__global__ void m_scale(int m, rows_t M, const double* dl, const double* dr, double* out) {
    int r = ROW;
    if (r >= m) return;
    double a = dl ? dl[r] : 1.0;
    for (int k = M.p[r]; k < M.p[r + 1]; ++k) out[k] = a * M.v[k] * dr[M.i[k]];
}
__global__ void m_sorted(int m, const int* p, const int* i, int* bad) {
    int r = ROW;
    if (r >= m) return;
    for (int k = p[r] + 1; k < p[r + 1]; ++k) if (i[k] <= i[k - 1]) { *bad = 1; return; }
}
/* x[at[k]] = max(x[at[k]], v[k]), indices repeated */
__global__ void m_scatter_max(int n, const i64* at, const double* v, double* x) {
    int k = ROW;
    if (k >= n) return;
    unsigned long long *p = (unsigned long long*)&x[at[k]], old = *p, seen;
    do {
        seen = old;
        if (__longlong_as_double((long long)seen) >= v[k]) break;
        old = atomicCAS(p, seen, (unsigned long long)__double_as_longlong(v[k]));
    } while (seen != old);
}

namespace {
struct DeviceMatrices : Matrices {
    rows_t G, Q;
    char* room = nullptr; size_t size = 0, used = 0;          /* device memory for the arguments and results of one call */

    DeviceMatrices(i64 m_, i64 n_, rows_t g, rows_t q) : G(g), Q(q) { m = m_; n = n_; }
    ~DeviceMatrices() { cudaFree(room); }

    void need(size_t doubles) {
        used = 0;
        if (doubles * 8 + 4096 <= size) return;
        CK(cudaFree(room)); size = doubles * 8 + 4096; CK(cudaMalloc(&room, size));
    }
    template <class T> T* take(i64 k) {
        T* a = (T*)(room + used);
        used += (k * sizeof(T) + 255) / 256 * 256;
        if (used > size) fail(cudaErrorMemoryAllocation, __LINE__);
        return a;
    }
    template <class T> const T* put(const T* host, i64 k) { T* a = take<T>(k); CK(cudaMemcpy(a, host, k * sizeof(T), cudaMemcpyHostToDevice)); return a; }
    template <class T> static void get(T* host, const T* a, i64 k) { CK(cudaGetLastError()); CK(cudaMemcpy(host, a, k * sizeof(T), cudaMemcpyDeviceToHost)); }

    void diagonal(double* d) override {
        need(n);
        double* o = take<double>(n);
        m_diagonal<<<GRID(n), TPB>>>((int)n, Q, o);
        get(d, o, n);
    }
    void coupled(char* out) override {
        need(n);
        char* o = take<char>(n);
        m_coupled<<<GRID(n), TPB>>>((int)n, Q, o);
        get(out, o, n);
    }
    void loose(const i32* map, i64 nc, Csr& out, char* rest) override {
        need(n + 3 * m);
        const int* dm = put(map, n); int *dc = take<int>(m), *da = take<int>(m); char* dr = take<char>(m);
        m_loose<<<GRID(m), TPB>>>((int)m, G, dm, dc, dr, NULL, NULL, NULL);
        std::vector<int> count(m), at(m);
        get(count.data(), dc, m); get(rest, dr, m);
        out.m = m; out.n = nc; out.p.assign(m + 1, 0);
        for (i64 r = 0; r < m; ++r) { at[r] = (int)out.p[r]; out.p[r + 1] = out.p[r] + count[r]; }
        const i64 nnz = out.p[m];
        out.i.resize(nnz); out.v.resize(nnz);
        if (!nnz) return;
        int* oi; double* ov;
        CK(cudaMalloc(&oi, nnz * sizeof(int))); CK(cudaMalloc(&ov, nnz * sizeof(double)));
        CK(cudaMemcpy(da, at.data(), m * sizeof(int), cudaMemcpyHostToDevice));
        m_loose<<<GRID(m), TPB>>>((int)m, G, dm, dc, dr, da, oi, ov);
        get(out.i.data(), oi, nnz); get(out.v.data(), ov, nnz);
        CK(cudaFree(oi)); CK(cudaFree(ov));
    }
    void keys(const char* cols, const char* rows, const double* x1, const double* x2, i64* nz, double* big, double* p1, double* p2) override {
        need(3 * n + 5 * m);
        const char *dc = put(cols, n), *dr = put(rows, m); const double *d1 = put(x1, n), *d2 = put(x2, n);
        i64* oz = take<i64>(m); double *ob = take<double>(m), *o1 = take<double>(m), *o2 = take<double>(m);
        m_keys<<<GRID(m), TPB>>>((int)m, G, dc, dr, d1, d2, oz, ob, o1, o2);
        get(nz, oz, m); get(big, ob, m); get(p1, o1, m); get(p2, o2, m);
    }
    void pairs(i64 np, const i64* k1, const i64* k2, const double* c1, const double* c2, const char* cols, const double* l, const double* u, double* sup,
               char* open) override {
        if (!np) return;
        need(3 * n + 6 * np);
        const i64 *a = put(k1, np), *b = put(k2, np); const double *s = put(c1, np), *t = put(c2, np), *dl = put(l, n), *du = put(u, n); const char* dc = put(cols, n);
        double* o = take<double>(np); char* f = take<char>(np);
        m_pairs<<<GRID(np), TPB>>>((int)np, G, a, b, s, t, dc, dl, du, o, f);
        get(sup, o, np); get(open, f, np);
    }
};
}  // namespace

/* the arrays of all these functions are on the device and stay with the caller */
extern "C" {
void* ra_matrices_new(i64 m, i64 n, const int* gp, const int* gi, const double* gv, const int* qp, const int* qi, const double* qv) {
    return static_cast<Matrices*>(new DeviceMatrices(m, n, {gp, gi, gv}, {qp, qi, qv}));
}
void ra_matrices_free(void* v) { delete (Matrices*)v; }
void ra_dose_rows(int nr, const i64* row, const double* sign, const int* map, const int* gp, const int* gi, const double* gv, const int* at, int* oi, double* ov) {
    if (nr) m_dose<<<GRID(nr), TPB>>>(nr, row, sign, map, {gp, gi, gv}, at, oi, ov);
    CK(cudaGetLastError());
}
void ra_operator_rows(int m, const int* tp, const int* ti, const double* tv, int nr, const int* ap, const int* ai, const double* av, int* count, const int* at, int* oi,
                      double* ov) {
    if (m) m_operator<<<GRID(m), TPB>>>(m, {tp, ti, tv}, nr, {ap, ai, av}, count, at, oi, ov);
    CK(cudaGetLastError());
}
void ra_abs_sums(int m, const int* p, const double* v, double* out) { if (m) m_abs_sums<<<GRID(m), TPB>>>(m, p, v, out); CK(cudaGetLastError()); }
void ra_scale(int m, const int* p, const int* i, const double* v, const double* dl, const double* dr, double* out) {
    if (m) m_scale<<<GRID(m), TPB>>>(m, {p, i, v}, dl, dr, out);
    CK(cudaGetLastError());
}
void ra_scatter_max(int n, const i64* at, const double* v, double* x) { if (n) m_scatter_max<<<GRID(n), TPB>>>(n, at, v, x); CK(cudaGetLastError()); }
/* whether the columns of every row increase */
int ra_sorted(int m, const int* p, const int* i) {
    int bad = 0, *d;
    CK(cudaMalloc(&d, sizeof(int))); CK(cudaMemset(d, 0, sizeof(int)));
    if (m) m_sorted<<<GRID(m), TPB>>>(m, p, i, d);
    CK(cudaGetLastError());
    CK(cudaMemcpy(&bad, d, sizeof(int), cudaMemcpyDeviceToHost)); CK(cudaFree(d));
    return !bad;
}
}
