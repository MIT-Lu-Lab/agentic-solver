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

/* The numerical kernels of the CPU solver, C11 with OpenMP: sparse products, the clustered weighted Gram matrix, the
   Cholesky factor and its solves, the row functions, and the iteration of the Gram-metric PDHG with its acceleration.
   BLAS and LAPACK are reached through function pointers given at start-up (ra_blas).  Dense matrices are stored by
   columns, lower triangle. */
#include "core.h"
#include "span.h"

static gemm_t gemm_; static potrf_t potrf_; static trtri_t trtri_; static spotrf_t spotrf_; static strtri_t strtri_;
void ra_blas(void* g, void* p, void* t, void* sp, void* st) {
    gemm_ = (gemm_t)g; potrf_ = (potrf_t)p; trtri_ = (trtri_t)t; spotrf_ = (spotrf_t)sp; strtri_ = (strtri_t)st;
}

void ra_threads(int n) { omp_set_num_threads(n); }

/* ---- sparse matrices by rows ---- */
static void mv(const csr_t* M, const double* x, double* y, int add) {
    int nt = threads_for((double)M->ptr[M->m] + M->m);
#pragma omp parallel num_threads(nt)
    {
        i64 lo, hi; share(M, omp_get_num_threads(), omp_get_thread_num(), &lo, &hi);
        for (i64 i = lo; i < hi; ++i) { double s = row_dot(M, i, x); y[i] = add ? y[i] + s : s; }
    }
}
void ra_mv(i64 m, i64 n, const i64* ptr, const i32* idx, const double* val, const double* x, double* y) {
    csr_t M = {m, n, ptr, idx, val};
    mv(&M, x, y, 0);
}
/* y = f(M)'x without a stored transpose: a private vector per thread; f(v) = v, |v| or v^2 for each entry */
enum { PLAIN, ABSOLUTE, SQUARE };
static inline __attribute__((always_inline)) void mtv(i64 m, i64 n, const i64* ptr, const i32* idx, const double* val, const double* x, double* y, const int f) {
    csr_t M = {m, n, ptr, idx, val};
    int nt = threads_for((double)ptr[m] + m);
    double* w = (double*)calloc((size_t)nt * n + 1, 8);
#pragma omp parallel num_threads(nt)
    {
        int t = omp_get_thread_num(), k = omp_get_num_threads();
        double* p = w + (size_t)t * n;
        i64 lo, hi; share(&M, k, t, &lo, &hi);
        for (i64 i = lo; i < hi; ++i) { double a = x[i]; if (a != 0.0) for (i64 j = ptr[i]; j < ptr[i + 1]; ++j) p[idx[j]] += a * (f == ABSOLUTE ? fabs(val[j]) : f == SQUARE ? val[j] * val[j] : val[j]); }
#pragma omp barrier
#pragma omp for schedule(static)
        for (i64 j = 0; j < n; ++j) { double s = 0.0; for (int r = 0; r < k; ++r) s += w[(size_t)r * n + j]; y[j] = s; }
    }
    free(w);
}
void ra_mtv(i64 m, i64 n, const i64* ptr, const i32* idx, const double* val, const double* x, double* y) { mtv(m, n, ptr, idx, val, x, y, PLAIN); }
void ra_mtv_squares(i64 m, i64 n, const i64* ptr, const i32* idx, const double* val, const double* x, double* y) { mtv(m, n, ptr, idx, val, x, y, SQUARE); }
/* y = |M| x */
static void mv_abs(const csr_t* M, const double* x, double* y) {
#pragma omp parallel num_threads(threads_for((double)M->ptr[M->m] + M->m))
    {
        i64 lo, hi; share(M, omp_get_num_threads(), omp_get_thread_num(), &lo, &hi);
        const i32* c = M->idx; const double* v = M->val;
        for (i64 i = lo; i < hi; ++i) {
            double s = 0.0; const i64 e = M->ptr[i + 1];
#pragma omp simd reduction(+ : s)
            for (i64 k = M->ptr[i]; k < e; ++k) s += fabs(v[k]) * x[c[k]];
            y[i] = s;
        }
    }
}
/* the row sums r and the column sums c of |K| for K = T [A; I] without cancellation, A nr x q */
void ra_abs_sums(i64 nr, i64 q, const i64* aptr, const i32* aidx, const double* aval, i64 m, const i64* tptr, const i32* tidx, const double* tval, double* r, double* c) {
    double *x = dnew(nr + q), *t = dnew(nr + q), *one = dnew(MAX(m, q));
    csr_t A = {nr, q, aptr, aidx, aval}, T = {m, nr + q, tptr, tidx, tval};
    for (i64 i = 0; i < MAX(m, q); ++i) one[i] = 1.0;
    mv_abs(&A, one, x);
    memcpy(x + nr, one, (size_t)q * 8);
    mv_abs(&T, x, r);
    mtv(m, nr + q, tptr, tidx, tval, one, t, ABSOLUTE);
    mtv(nr, q, aptr, aidx, aval, t, c, ABSOLUTE);
    for (i64 j = 0; j < q; ++j) c[j] += t[nr + j];
    free(x); free(t); free(one);
}
/* the transpose by rows, and for each of its entries the position of the entry in M */
void ra_transpose(i64 m, i64 n, const i64* ptr, const i32* idx, i64* tptr, i32* tidx, i64* pos) {
    int nt = omp_get_max_threads();
    csr_t M = {m, n, ptr, idx, NULL};
    i64* cnt = (i64*)calloc((size_t)nt * n + 1, 8);
#pragma omp parallel num_threads(nt)
    {
        int t = omp_get_thread_num(), k = omp_get_num_threads();
        i64* c = cnt + (size_t)t * n;
        i64 lo, hi; share(&M, k, t, &lo, &hi);
        for (i64 j = ptr[lo]; j < ptr[hi]; ++j) c[idx[j]]++;
#pragma omp barrier
#pragma omp single
        {
            i64 s = 0;
            for (i64 j = 0; j < n; ++j) { tptr[j] = s; for (int r = 0; r < k; ++r) { i64* p = &cnt[(size_t)r * n + j]; i64 a = *p; *p = s; s += a; } }
            tptr[n] = s;
        }
        for (i64 i = lo; i < hi; ++i) for (i64 j = ptr[i]; j < ptr[i + 1]; ++j) { i64 p = c[idx[j]]++; tidx[p] = (i32)i; pos[p] = j; }
    }
    free(cnt);
}
void ra_take(i64 n, const double* a, const i64* pos, double* out) {
#pragma omp parallel for schedule(static)
    for (i64 i = 0; i < n; ++i) out[i] = a[pos[i]];
}

/* ---- sparse matrices ---- */
/* the rows `rows` (NULL: all) with the columns map[j] >= 0 renumbered to map[j]; keep (NULL: all) masks rows out, drop leaves
   zeros out.  First call with oidx NULL: fills optr; second: the entries */
void ra_select(i64 nr, const i64* rows, const i64* ptr, const i32* idx, const double* val, const i32* map, const signed char* keep, int drop,
               i64* optr, i32* oidx, double* oval) {
#pragma omp parallel for schedule(guided, 256)
    for (i64 r = 0; r < nr; ++r) {
        i64 i = rows ? rows[r] : r, c = oidx ? optr[r] : 0;
        if (!keep || keep[i])
            for (i64 k = ptr[i]; k < ptr[i + 1]; ++k) {
                i32 j = map ? map[idx[k]] : idx[k];
                if (j < 0 || (drop && val[k] == 0.0)) continue;
                if (oidx) { oidx[c] = j; oval[c] = val[k]; }
                ++c;
            }
        if (!oidx) optr[r + 1] = c;
    }
    if (!oidx) { optr[0] = 0; for (i64 r = 0; r < nr; ++r) optr[r + 1] += optr[r]; }
}
int ra_sorted(i64 m, const i64* ptr, const i32* idx) {
    int bad = 0;
#pragma omp parallel for schedule(guided, 256) reduction(| : bad)
    for (i64 i = 0; i < m; ++i) for (i64 k = ptr[i] + 1; k < ptr[i + 1]; ++k) bad |= idx[k] < idx[k - 1];
    return !bad;
}
void ra_scale(i64 m, const i64* ptr, const i32* idx, const double* val, const double* dl, const double* dr, double* out) {
#pragma omp parallel for schedule(guided, 256)
    for (i64 i = 0; i < m; ++i) for (i64 k = ptr[i]; k < ptr[i + 1]; ++k) out[k] = (dl ? dl[i] : 1.0) * val[k] * (dr ? dr[idx[k]] : 1.0);
}
void ra_to_dense(i64 q, const i64* ptr, const i32* idx, const double* val, double* D) {
#pragma omp parallel for schedule(static)
    for (i64 j = 0; j < q; ++j) { memset(D + j * q, 0, (size_t)q * 8); for (i64 k = ptr[j]; k < ptr[j + 1]; ++k) D[j * q + idx[k]] = val[k]; }
}

/* ---- the weighted Gram matrix A' diag(w) A (lower triangle, by columns) ----
   Dense rows go by clusters: consecutive rows of an order in which neighbors touch the same columns, stored as a dense
   block on the union U of their columns.  The matrix is cut into tiles; a tile adds up the products of the clusters'
   columns that fall into it in a buffer that stays in the cache, and belongs to one thread.  Sparse rows go by outer
   products, the thread of a column adding its part of every row. */
typedef struct { uint64_t key; i64 row; } keyed_t;
static int by_key(const void* a, const void* b) {
    const keyed_t *x = (const keyed_t*)a, *y = (const keyed_t*)b;
    return x->key != y->key ? (x->key < y->key ? -1 : 1) : (x->row > y->row) - (x->row < y->row);
}
/* the rows with at least `least` entries, ordered by the set of column blocks they touch (blocks of `width` columns, at most 64),
   so that neighbors have similar columns; returns their number */
i64 ra_similar_rows(i64 m, i64 q, const i64* ptr, const i32* idx, double least, i64 width, i64* order) {
    const i64 nb = (q + width - 1) / width;
    keyed_t* k = (keyed_t*)malloc((size_t)(m + 1) * sizeof *k);
    i64 n = 0;
    for (i64 i = 0; i < m; ++i) if ((double)(ptr[i + 1] - ptr[i]) >= least) k[n++].row = i;
#pragma omp parallel for schedule(guided, 256)
    for (i64 r = 0; r < n; ++r) {
        uint64_t s = 0;
        for (i64 j = ptr[k[r].row]; j < ptr[k[r].row + 1]; ++j) s |= (uint64_t)1 << (nb - 1 - idx[j] / (i32)width);
        k[r].key = s;
    }
    qsort(k, (size_t)n, sizeof *k, by_key);
    for (i64 r = 0; r < n; ++r) order[r] = k[r].row;
    free(k);
    return n;
}
typedef struct { i64 n; const i64* rows; i64 nu; i32* U; i32* tp; double* D; } cluster_t;
typedef struct {
    i64 m, q; int nb, ntile;                             /* tile width and number of tiles */
    csr_t A; const i64* tptr; const i32* tidx; const i64* tpos;
    i64 nc; cluster_t* c; i64* order; char* clustered;
} gram_t;
#define RATE_DENSE 3.0e10                                /* flops per second and thread of a small matrix product */
#define RATE_OUTER 5.0e8                                 /* scattered additions per second and thread */
#define RATE_TILE 6.0e8                                  /* entries per second and thread between a buffer and the matrix */

void* ra_gram_new(i64 m, i64 q, const i64* ptr, const i32* idx, const double* val, const i64* tptr, const i32* tidx, const i64* tpos,
                  i64 nsel, const i64* sel, i64 size) {
    gram_t* g = (gram_t*)calloc(1, sizeof *g);
    g->m = m; g->q = q; g->nb = 192; g->ntile = (int)((q + g->nb - 1) / g->nb);
    g->A = (csr_t){m, q, ptr, idx, val}; g->tptr = tptr; g->tidx = tidx; g->tpos = tpos;
    g->order = (i64*)malloc((size_t)(nsel + 1) * 8); memcpy(g->order, sel, (size_t)nsel * 8);
    g->nc = (nsel + size - 1) / size; g->c = (cluster_t*)calloc((size_t)g->nc + 1, sizeof(cluster_t));
    g->clustered = (char*)calloc((size_t)m + 1, 1);
#pragma omp parallel
    {
        i32* pos = (i32*)malloc((size_t)q * 4);
#pragma omp for schedule(dynamic)
        for (i64 k = 0; k < g->nc; ++k) {
            cluster_t* c = g->c + k;
            c->rows = g->order + k * size; c->n = MIN(size, nsel - k * size);
            memset(pos, 0, (size_t)q * 4);
            double outer = 0.0;
            for (i64 r = 0; r < c->n; ++r) {
                i64 i = c->rows[r], len = ptr[i + 1] - ptr[i];
                outer += 0.5 * (double)len * len;
                for (i64 j = ptr[i]; j < ptr[i + 1]; ++j) pos[idx[j]] = 1;
            }
            i64 nu = 0;
            for (i64 j = 0; j < q; ++j) nu += pos[j];
            double dense = (double)c->n * nu * nu / RATE_DENSE + 0.5 * (double)nu * nu / RATE_TILE;
            if (outer / RATE_OUTER < dense) { c->n = 0; continue; }
            c->nu = nu; c->U = (i32*)malloc((size_t)(nu + 1) * 4); c->tp = (i32*)calloc((size_t)g->ntile + 1, 4);
            nu = 0;
            for (i64 j = 0; j < q; ++j) if (pos[j]) { c->U[nu] = (i32)j; pos[j] = (i32)nu++; }
            for (int t = 0, u = 0; t <= g->ntile; ++t) { while (u < nu && c->U[u] < (i64)t * g->nb) ++u; c->tp[t] = u; }
            c->D = dnew(c->n * nu); memset(c->D, 0, (size_t)(c->n * nu) * 8);
            for (i64 r = 0; r < c->n; ++r) {
                i64 i = c->rows[r];
                g->clustered[i] = 1;
                for (i64 j = ptr[i]; j < ptr[i + 1]; ++j) c->D[(i64)pos[idx[j]] * c->n + r] = val[j];
            }
        }
        free(pos);
    }
    return g;
}
void ra_gram_free(void* v) {
    gram_t* g = (gram_t*)v;
    if (!g) return;
    for (i64 k = 0; k < g->nc; ++k) { free(g->c[k].U); free(g->c[k].tp); free(g->c[k].D); }
    free(g->c); free(g->order); free(g->clustered); free(g);
}
typedef struct { i64 n; const double* D; double* own; double* w; } active_t;    /* a cluster's rows of nonzero weight */

/* S += A' diag(w) A (lower triangle; BLAS must run on the calling thread alone) */
void ra_gram_add(void* v, const double* w, double* S) {
    gram_t* g = (gram_t*)v;
    const i64 q = g->q;
    active_t* act = (active_t*)calloc((size_t)g->nc + 1, sizeof(active_t));
    char* outer = (char*)calloc((size_t)g->m + 1, 1);
    int any = 0;
    double work = 0.0;
#pragma omp parallel for schedule(dynamic) reduction(+ : work)
    for (i64 k = 0; k < g->nc; ++k) {
        const cluster_t* c = g->c + k;
        if (!c->n) continue;
        i64 n = 0; double out = 0.0;
        for (i64 r = 0; r < c->n; ++r) if (w[c->rows[r]] != 0.0) { ++n; double len = (double)(g->A.ptr[c->rows[r] + 1] - g->A.ptr[c->rows[r]]); out += 0.5 * len * len; }
        if (!n) continue;
        double nu2 = (double)c->nu * c->nu;
        if (out / RATE_OUTER < n * nu2 / RATE_DENSE + 0.5 * nu2 / RATE_TILE) {
            for (i64 r = 0; r < c->n; ++r) if (w[c->rows[r]] != 0.0) outer[c->rows[r]] = 1;
            continue;
        }
        active_t* a = act + k;
        a->n = n; a->w = dnew(n); work += n * nu2;
        if (n == c->n) { a->D = c->D; for (i64 r = 0; r < n; ++r) a->w[r] = w[c->rows[r]]; continue; }
        i64* sel = (i64*)malloc((size_t)n * 8); n = 0;
        for (i64 r = 0; r < c->n; ++r) if (w[c->rows[r]] != 0.0) { a->w[n] = w[c->rows[r]]; sel[n++] = r; }
        a->own = dnew(n * c->nu); a->D = a->own;
        for (i64 j = 0; j < c->nu; ++j) for (i64 r = 0; r < n; ++r) a->own[j * n + r] = c->D[j * c->n + sel[r]];
        free(sel);
    }
#pragma omp parallel for schedule(static) reduction(| : any)
    for (i64 i = 0; i < g->m; ++i) { if (!g->clustered[i] && w[i] != 0.0) outer[i] = 1; any |= outer[i]; }
    if (work > 0.0) {
        const int nt = g->ntile, nb = g->nb;
        const i64 pairs = (i64)nt * (nt + 1) / 2;
#pragma omp parallel
        {
            double* W = dnew(0); i64 cap = 0;
            double* C = dnew((i64)nb * nb);
            const double one = 1.0, zero = 0.0;
#pragma omp for schedule(dynamic)
            for (i64 p = 0; p < pairs; ++p) {
                i64 r = p; int J = 0;
                while (r >= nt - J) { r -= nt - J; ++J; }
                int I = J + (int)r;
                for (i64 k = 0; k < g->nc; ++k) {
                    const active_t* a = act + k;
                    if (!a->D) continue;
                    const cluster_t* c = g->c + k;
                    int j0 = c->tp[J], nj = c->tp[J + 1] - j0, i0 = c->tp[I], ni = c->tp[I + 1] - i0, n = (int)a->n;
                    if (!nj || !ni) continue;
                    if ((i64)n * nj > cap) { free(W); cap = (i64)n * nb; W = dnew(cap); }
                    const double* Dj = a->D + (i64)j0 * n;
                    for (int j = 0; j < nj; ++j) { const double* d = Dj + (i64)j * n; double* o = W + (i64)j * n;
#pragma omp simd
                        for (int l = 0; l < n; ++l) o[l] = a->w[l] * d[l]; }
                    gemm_("T", "N", &ni, &nj, &n, &one, a->D + (i64)i0 * n, &n, W, &n, &zero, C, &ni);
                    for (int j = 0; j < nj; ++j) {
                        double* s = S + (i64)c->U[j0 + j] * q; const double* t = C + (i64)j * ni; const i32* u = c->U + i0;
                        for (int i = I == J ? j : 0; i < ni; ++i) s[u[i]] += t[i];
                    }
                }
            }
            free(W); free(C);
        }
    }
    if (any) {
        const csr_t* A = &g->A;
#pragma omp parallel for schedule(dynamic, 16)
        for (i64 j = 0; j < q; ++j) {
            double* s = S + j * q;
            for (i64 k = g->tptr[j]; k < g->tptr[j + 1]; ++k) {
                i64 r = g->tidx[k];
                if (!outer[r]) continue;
                i64 p = g->tpos[k], e = A->ptr[r + 1];
                double a = w[r] * A->val[p];
                for (; p < e; ++p) s[A->idx[p]] += a * A->val[p];
            }
        }
    }
    for (i64 k = 0; k < g->nc; ++k) { free(act[k].own); free(act[k].w); }
    free(act); free(outer);
}
void ra_zero(i64 n, double* a) {
#pragma omp parallel for schedule(static)
    for (i64 i = 0; i < n; ++i) a[i] = 0.0;
}
/* the lower triangle of S = H + Gf + om Gp */
void ra_assemble(i64 q, const double* H, const double* Gf, const double* Gp, double om, float* S) {
#pragma omp parallel for schedule(dynamic, 16)
    for (i64 j = 0; j < q; ++j) {
        const double* h = H + j * q; const double *f = Gf + j * q, *p = Gp + j * q; float* s = S + j * q;
#pragma omp simd
        for (i64 i = j; i < q; ++i) s[i] = (float)(h[i] + f[i] + om * p[i]);
    }
}

/* S += R' diag(w) R for n dense rows R (by rows), lower triangle */
void ra_dense_rows(i64 q, i64 n, const double* R, const double* w, double* S) {
#pragma omp parallel for schedule(dynamic, 16)
    for (i64 j = 0; j < q; ++j) for (i64 r = 0; r < n; ++r) {
        const double* k = R + r * q; double a = w[r] * k[j], *s = S + j * q;
        if (a == 0.0) continue;
#pragma omp simd
        for (i64 i = j; i < q; ++i) s[i] += a * k[i];
    }
}
/* ---- Cholesky factor and solves by block substitution with inverted diagonal blocks ----
   The solves may use the factor rounded to single precision: a step only needs the solution of S d = g to a small relative
   error, and g goes to zero. */
void* ra_chol_new(i64 q) { chol_t* h = (chol_t*)calloc(1, sizeof *h); h->q = q; return h; }
void ra_chol_free(void* v) { chol_t* h = (chol_t*)v; if (h) { free(h->Di); free(h->Fi); free(h); } }
/* S = L L' in place, kept by the caller; solves in double.  Returns the info of potrf.  BLAS may use all threads here */
int ra_chol(void* v, double* S) {
    chol_t* h = (chol_t*)v;
    const i64 q = h->q; const int n = (int)q; int info = 0, bad = 0;
    const i64 nbl = (q + SB - 1) / SB;
    potrf_("L", &n, S, &n, &info);
    if (info) return info;
    h->L = S; h->single = 0;
    if (!h->Di) h->Di = dnew(nbl * SB * SB);
#pragma omp parallel for schedule(dynamic) reduction(| : bad)
    for (i64 b = 0; b < nbl; ++b) {
        const i64 j0 = b * SB; const int w = (int)MIN(SB, q - j0), ld = SB; int e = 0;
        double* D = h->Di + b * SB * SB;
        memset(D, 0, SB * SB * 8);
        for (int j = 0; j < w; ++j) for (int i = j; i < w; ++i) D[j * SB + i] = S[(j0 + j) * q + j0 + i];
        trtri_("L", "N", &w, D, &ld, &e);
        bad |= e;
    }
    return bad;
}
/* the same in single precision */
int ra_chols(void* v, float* S) {
    chol_t* h = (chol_t*)v;
    const i64 q = h->q; const int n = (int)q; int info = 0, bad = 0;
    const i64 nbl = (q + SB - 1) / SB;
    spotrf_("L", &n, S, &n, &info);
    if (info) return info;
    h->F = S; h->single = 1;
    if (!h->Fi) h->Fi = fnew(nbl * SB * SB);
#pragma omp parallel for schedule(dynamic) reduction(| : bad)
    for (i64 b = 0; b < nbl; ++b) {
        const i64 j0 = b * SB; const int w = (int)MIN(SB, q - j0), ld = SB; int e = 0;
        float* D = h->Fi + b * SB * SB;
        memset(D, 0, SB * SB * sizeof(float));
        for (int j = 0; j < w; ++j) for (int i = j; i < w; ++i) D[j * SB + i] = S[(j0 + j) * q + j0 + i];
        strtri_("L", "N", &w, D, &ld, &e);
        bad |= e;
    }
    return bad;
}
/* one thread's part of a solve in place; called by every thread of a team (tmp: SB shared elements) */
#define SOLVE(NAME, HALF, T, LFAC, DINV)                                                                                                   \
static void NAME##_forward(const chol_t* h, T* y, T* tmp, int t, int k) {                                                                             \
    const i64 q = h->q, nbl = (q + SB - 1) / SB;                                                                                     \
    for (i64 b = 0; b < nbl; ++b) {                                                                                                  \
        const i64 j0 = b * SB, w = MIN(SB, q - j0), j1 = j0 + w, n = q - j1;                                                         \
        const T* D = DINV + b * SB * SB;                                                                                             \
        if (t == 0) {                                                                                                                \
            memset(tmp, 0, SB * sizeof(T));                                                                                          \
            for (i64 j = 0; j < w; ++j) { T a = y[j0 + j]; const T* d = D + j * SB; for (i64 i = j; i < w; ++i) tmp[i] += a * d[i]; } \
            memcpy(y + j0, tmp, (size_t)w * sizeof(T));                                                                              \
        }                                                                                                                            \
        if (!n) break;                                                                                                               \
        BARRIER                                                                                                                      \
        const i64 lo = j1 + cut_(n, t, k), hi = j1 + cut_(n, t + 1, k);                                                              \
        i64 j = 0;                                                                                                                   \
        for (; j + 4 <= w; j += 4) {                                                                                                 \
            const T *a = LFAC + (j0 + j) * q, *c = a + q, *d = c + q, *e = d + q;                                                    \
            T x0 = y[j0 + j], x1 = y[j0 + j + 1], x2 = y[j0 + j + 2], x3 = y[j0 + j + 3];                                            \
            _Pragma("omp simd")                                                                                                      \
            for (i64 i = lo; i < hi; ++i) y[i] -= a[i] * x0 + c[i] * x1 + d[i] * x2 + e[i] * x3;                                     \
        }                                                                                                                            \
        for (; j < w; ++j) { const T* a = LFAC + (j0 + j) * q; T x0 = y[j0 + j]; for (i64 i = lo; i < hi; ++i) y[i] -= a[i] * x0; }  \
        BARRIER                                                                                                                      \
    }                                                                                                                                \
}                                                                                                                                    \
void HALF(const chol_t* h, T* y, T* tmp, int t, int k) {                                                                             \
    const i64 q = h->q, nbl = (q + SB - 1) / SB;                                                                                     \
    for (i64 b = nbl - 1; b >= 0; --b) {                                                                                             \
        const i64 j0 = b * SB, w = MIN(SB, q - j0), j1 = j0 + w;                                                                     \
        const T* D = DINV + b * SB * SB;                                                                                             \
        if (j1 < q) {                                                                                                                \
            for (i64 j = j0 + w * t / k; j < j0 + w * (t + 1) / k; ++j) {                                                            \
                const T* a = LFAC + j * q; T r = 0;                                                                                  \
                _Pragma("omp simd reduction(+ : r)")                                                                                 \
                for (i64 i = j1; i < q; ++i) r += a[i] * y[i];                                                                       \
                y[j] -= r;                                                                                                           \
            }                                                                                                                        \
            BARRIER                                                                                                                  \
        }                                                                                                                            \
        if (t == 0) {                                                                                                                \
            for (i64 j = 0; j < w; ++j) { const T* d = D + j * SB; T r = 0; for (i64 i = j; i < w; ++i) r += d[i] * y[j0 + i]; tmp[j] = r; } \
            memcpy(y + j0, tmp, (size_t)w * sizeof(T));                                                                              \
        }                                                                                                                            \
        BARRIER                                                                                                                      \
    }                                                                                                                                \
}                                                                                                                                    \
void NAME(const chol_t* h, T* y, T* tmp, int t, int k) { NAME##_forward(h, y, tmp, t, k); BARRIER HALF(h, y, tmp, t, k); }
SOLVE(solve64, backward64, double, h->L, h->Di)
SOLVE(solve32, backward32, float, h->F, h->Fi)
void ra_solve(void* v, const double* b, double* x) {
    chol_t* h = (chol_t*)v;
    double t64[SB]; float t32[SB]; float* f = fnew(h->q);
    if (h->single) for (i64 i = 0; i < h->q; ++i) f[i] = (float)b[i]; else memcpy(x, b, (size_t)h->q * 8);
#pragma omp parallel num_threads(threads_for((double)h->q * h->q))
    { int t = omp_get_thread_num(), k = omp_get_num_threads(); if (h->single) solve32(h, f, t32, t, k); else solve64(h, x, t64, t, k); }
    if (h->single) for (i64 i = 0; i < h->q; ++i) x[i] = f[i];
    free(f);
}

void symmetric_add(const csr_t* H, const double* Hd, i64 q, const double* x, double* out, double* priv, int t, int k) {
    if (!Hd) { i64 a, b; share(H, k, t, &a, &b); for (i64 j = a; j < b; ++j) out[j] += row_dot(H, j, x); return; }
    double* p = priv + (size_t)t * q;                        /* both halves of the matrix in one pass over the triangle */
    memset(p, 0, (size_t)q * 8);
#pragma omp for schedule(dynamic, 8)
    for (i64 j = 0; j < q; ++j) {
        const double* a = Hd + j * q; double xj = x[j], r = a[j] * xj;
#pragma omp simd reduction(+ : r)
        for (i64 i = j + 1; i < q; ++i) { p[i] += a[i] * xj; r += a[i] * x[i]; }
        p[j] += r;
    }
    const i64 lo = cut_(q, t, k), hi = cut_(q, t + 1, k);
    for (int r = 0; r < k; ++r) { const double* z = priv + (size_t)r * q; for (i64 j = lo; j < hi; ++j) out[j] += z[j]; }
}

/* ---- row functions (pwq_t, core.h) ---- */
/* z = argmin f(r) + s/2 (r - v)^2 per row (s NULL: 1); curv (may be NULL): second derivative there, -1 at a kink or bound */
void ra_prox(i64 m, const i64* ptr, const double* b, const double* G, const double* S, const double* lo, const double* hi, const double* v,
             const double* s, double* z, double* curv) {
    pwq_t f = {m, ptr, b, G, S, lo, hi};
#pragma omp parallel for schedule(static) num_threads(threads_for(8.0 * m))
    for (i64 i = 0; i < m; ++i) {
        int seg, kink; double r = pwq_prox(&f, i, v[i], s ? s[i] : 1.0, &seg, &kink);
        if (z) z[i] = r;
        if (curv) curv[i] = kink ? -1.0 : f.S[ptr[i] + i + seg];
    }
}

/* the budget groups: projection onto {z <= cap, sum vol (z - t)_+ <= L}: z_i = min(cap, max(t, v_i - lam sh_i)) where
   v_i > t, lam >= 0 the root of the equation (0 if it holds without); safeguarded Newton from the last multiplier */
static double sum_parts(const double* part, int k, int e) { double s = 0.0; for (int r = 0; r < k; ++r) s += part[r * 8 + e]; return s; }
static void budget_group(const bud_t* B, i64 g, const double* v, const double* sh, double* lam_io, double* z, double* part, int th, int k) {
    const i64 a = B->ptr[g], n = B->ptr[g + 1] - a; const double *vol = B->vol + a, *t = B->t + a, *cap = B->cap + a, L = B->L[g];
    const i64 i0 = cut_(n, th, k), i1 = cut_(n, th + 1, k);
    double lam = *lam_io, lo = 0.0, hi = -1.0, *mine = part + th * 8;
    BARRIER
    for (int it = 0; it < 100; ++it) {
        double s = 0.0, d = 0.0, top = 0.0;
#pragma omp simd reduction(+ : s, d) reduction(max : top)
        for (i64 i = i0; i < i1; ++i) {
            double w = v[i] - lam * sh[i], in = v[i] > t[i] ? 1.0 : 0.0, x = fmin(cap[i], in != 0.0 ? fmax(t[i], w) : v[i]);
            z[i] = x; s += vol[i] * fmax(x - t[i], 0.0);
            d += in != 0.0 && w > t[i] && w < cap[i] ? vol[i] * sh[i] : 0.0;
            top = fmax(top, in != 0.0 ? (v[i] - t[i]) / sh[i] : 0.0);
        }
        mine[0] = s; mine[1] = d; mine[2] = top;
        BARRIER
        s = sum_parts(part, k, 0); d = sum_parts(part, k, 1);
        for (int r = 0; r < k; ++r) top = fmax(top, part[r * 8 + 2]);
        BARRIER
        if (hi < 0.0) hi = top;
        if (fabs(s - L) <= 1e-12 * L || (lam == 0.0 && s <= L)) break;
        if (s > L) lo = lam; else hi = MIN(hi, lam);
        if (hi - lo <= 1e-15 * hi) break;
        double nx = d > 0.0 ? lam + (s - L) / d : -1.0;
        lam = nx > lo && nx < hi ? nx : (s <= L && lo == 0.0 && nx <= 0.0) ? 0.0 : 0.5 * (lo + hi);
    }
    if (th == 0) *lam_io = lam;
}
/* the max-type groups: f(r) = c max(0, max_i sg_i (r_i - b_i)); r_i = v_i - (e_i - th)_+ / sg_i, e = sg (v - b), th >= 0 the
   root of sum wt (e - th)_+ = c, wt = sig / sg^2 (0 if the sum at 0 is at most c): Newton, monotone after one step */
static void max_group(const max_t_* M, i64 g, const double* v, const double* sig, double* th_io, double* z, double* part, int t, int k) {
    const i64 a = M->ptr[g], n = M->ptr[g + 1] - a; const double *sg = M->sg + a, *b = M->b + a, c = M->c[g];
    const i64 i0 = cut_(n, t, k), i1 = cut_(n, t + 1, k);
    double th = *th_io, *mine = part + t * 8;
    BARRIER
    for (int it = 0; it < 60; ++it) {
        double h = 0.0, d = 0.0;
        for (i64 i = i0; i < i1; ++i) { double e = sg[i] * (v[i] - b[i]) - th; if (e > 0.0) { double w = sig[i] / (sg[i] * sg[i]); h += w * e; d += w; } }
        mine[0] = h; mine[1] = d;
        BARRIER
        h = sum_parts(part, k, 0); d = sum_parts(part, k, 1);
        BARRIER
        double tn = d > 0.0 ? fmax(th + (h - c) / d, 0.0) : 0.0;
        if (fabs(h - c) <= 1e-12 * c || (th == 0.0 && h <= c) || fabs(tn - th) <= 4e-16 * fabs(th)) break;
        th = tn;
    }
    for (i64 i = i0; i < i1; ++i) z[i] = v[i] - fmax(sg[i] * (v[i] - b[i]) - th, 0.0) / sg[i];
    if (t == 0) *th_io = th;
}
/* ---- the iteration ---- */
#define AAMAX 32
#define PW (2 * (AAMAX + 2) + 8)                         /* room of one thread for its partial sums */
typedef struct {
    i64 q, m, ne;
    csr_t A, At, T, Tt, H; const double* Hd;             /* K = T [A; I], scaled; H sparse, or dense (lower triangle) in Hd */
    const double *c, *Dr, *Dr2;
    pwq_t f; bud_t B; max_t_ M; span_t W;
    double *lam, *th, *wd;                                   /* multipliers of the groups */
    const double *s; double* sh;                         /* row weights; shifts of the budget rows */
    chol_t* chol;
    double *u, *y, *v, *ut, *yt, *vt, *w, *z;            /* the point, and the step from it */
    double *g, *d, *te, *gv, *gs, *gz, *arg, *sig, *part, *priv, t64[SB];
    float *f32, t32[SB];
    int aa, hist, n, col, cur, fb; double rho, rn_prev;  /* acceleration: memory, history, ring position */
    double *F[2][3], *P[3], *X[3], *R, *BU, *BY, *BV, *fbp[3], GG[(AAMAX + 2) * (AAMAX + 2)];
    int nh, mix; double gam[AAMAX];
} loop_t;

/* out = K x for x on the columns (te: work of size ne + q) */
static void Kx(loop_t* h, const double* x, double* out) {
    mv(&h->A, x, h->te, 0);
    memcpy(h->te + h->ne, x, (size_t)h->q * 8);
    mv(&h->T, h->te, out, 0);
}
static void Ktx(loop_t* h, const double* y, double* out) {
    mv(&h->Tt, y, h->te, 0);
    mv(&h->At, h->te, out, 0);
    const double* e = h->te + h->ne;
    for (i64 j = 0; j < h->q; ++j) out[j] += e[j];
}
static void Hx_add(loop_t* h, const double* x, double* out) {
    if (!h->Hd) { mv(&h->H, x, out, 1); return; }
    const i64 q = h->q; int nt = threads_for((double)q * q);
    double* w = (double*)calloc((size_t)nt * q, 8);
#pragma omp parallel num_threads(nt)
    {
        int t = omp_get_thread_num(), k = omp_get_num_threads();
        double* p = w + (size_t)t * q;
#pragma omp for schedule(dynamic, 8)
        for (i64 j = 0; j < q; ++j) {
            const double* a = h->Hd + j * q; double xj = x[j], s = a[j] * xj;
#pragma omp simd reduction(+ : s)
            for (i64 i = j + 1; i < q; ++i) { p[i] += a[i] * xj; s += a[i] * x[i]; }
            p[j] += s;
        }
#pragma omp for schedule(static)
        for (i64 j = 0; j < q; ++j) for (int r = 0; r < k; ++r) out[j] += w[(size_t)r * q + j];
    }
    free(w);
}
void ra_K(void* v, const double* x, double* out) { Kx((loop_t*)v, x, out); }
void ra_Kt(void* v, const double* y, double* out) { Ktx((loop_t*)v, y, out); }
void ra_H(void* v, const double* x, double* out) { memset(out, 0, (size_t)((loop_t*)v)->q * 8); Hx_add((loop_t*)v, x, out); }

void* ra_loop_new(i64 q, i64 m, i64 ne, int memory, double rho) {
    loop_t* h = (loop_t*)calloc(1, sizeof *h);
    h->q = q; h->m = m; h->ne = ne; h->aa = memory; h->rho = rho; h->rn_prev = INFINITY;
    const i64 dim[3] = {q, m, m};
    for (int k = 0; k < 3; ++k) {
        for (int e = 0; e < 2; ++e) { h->F[e][k] = dnew(dim[k]); }
        h->P[k] = dnew(dim[k]); h->X[k] = dnew(dim[k]);
    }
    h->R = dnew((memory + 2) * m); h->BU = dnew(memory * q); h->BY = dnew(memory * m); h->BV = dnew(memory * m);
    memset(h->R, 0, (size_t)(memory + 2) * m * 8);
    h->ut = dnew(q); h->yt = dnew(m); h->vt = dnew(m); h->w = dnew(m); h->z = dnew(m);
    h->g = dnew(q); h->d = dnew(q); h->te = dnew(ne + q); h->sh = dnew(m); h->gv = dnew(m); h->gs = dnew(m); h->gz = dnew(m);
    h->f32 = fnew(q); h->arg = dnew(m); h->sig = dnew(m);
    h->part = dnew((i64)omp_get_max_threads() * PW); h->priv = dnew((i64)omp_get_max_threads() * q);
    return h;
}
void ra_loop_free(void* v) {
    loop_t* h = (loop_t*)v;
    if (!h) return;
    for (int k = 0; k < 3; ++k) { free(h->F[0][k]); free(h->F[1][k]); free(h->P[k]); free(h->X[k]); }
    free(h->R); free(h->BU); free(h->BY); free(h->BV); free(h->ut); free(h->yt); free(h->vt); free(h->w); free(h->z);
    free(h->g); free(h->d); free(h->te); free(h->sh); free(h->gv); free(h->gs); free(h->gz); free(h->f32); free(h->arg); free(h->sig); free(h->part); free(h->priv); free(h);
}
/* which: 0 A, 1 A', 2 T, 3 T', 4 H */
void ra_loop_matrix(void* v, int which, i64 m, i64 n, const i64* ptr, const i32* idx, const double* val) {
    loop_t* h = (loop_t*)v; csr_t M = {m, n, ptr, idx, val};
    csr_t* at[5] = {&h->A, &h->At, &h->T, &h->Tt, &h->H}; *at[which] = M;
}
void ra_loop_dense(void* v, const double* H) { ((loop_t*)v)->Hd = H; }
void ra_loop_data(void* v, const double* c, const double* Dr, const double* Dr2, const i64* ptr, const double* b, const double* G, const double* S,
                  const double* lo, const double* hi, i64 nb, const i64* bptr, const i64* bidx, const double* vol, const double* t, const double* cap,
                  const double* L, double* lam, i64 nm, const i64* mptr, const i64* midx, const double* sg, const double* mb, const double* mc, double* th,
                  i64 nw, const i64* wptr, const i64* widx, const double* wg, const double* wb, const double* wc,
                  const double* least, const double* most, double* wd) {
    loop_t* h = (loop_t*)v;
    h->c = c; h->Dr = Dr; h->Dr2 = Dr2; h->f = (pwq_t){h->m, ptr, b, G, S, lo, hi};
    h->B = (bud_t){nb, bptr, bidx, vol, t, cap, L}; h->M = (max_t_){nm, mptr, midx, sg, mb, mc}; h->lam = lam; h->th = th;
    h->W = (span_t){nw, wptr, widx, wg, wb, wc, least, most}; h->wd = wd;
}
/* the weights s and the factor that holds them; ref: the weight the shifts of the budget rows are relative to */
void ra_loop_weights(void* v, const double* s, void* chol, double ref) {
    loop_t* h = (loop_t*)v; h->s = s; h->chol = (chol_t*)chol;
    for (i64 k = 0; k < (h->B.ng ? h->B.ptr[h->B.ng] : 0); ++k) h->sh[k] = h->B.vol[k] * (ref / s[h->B.idx[k]]);
}
double* ra_loop_vector(void* v, int which) {
    loop_t* h = (loop_t*)v; double* a[8] = {h->u, h->y, h->v, h->ut, h->yt, h->vt, h->w, h->z}; return a[which];
}
/* sets the current point and drops the history */
void ra_loop_point(void* v, const double* u, const double* y, const double* Ku) {
    loop_t* h = (loop_t*)v;
    memmove(h->P[0], u, (size_t)h->q * 8); memmove(h->P[1], y, (size_t)h->m * 8); memmove(h->P[2], Ku, (size_t)h->m * 8);
    h->u = h->P[0]; h->y = h->P[1]; h->v = h->P[2];
    h->hist = 0; h->n = 0; h->fb = 0; h->rn_prev = INFINITY;
}
/* the rows of groups: z from the arguments arg and weights sig (NULL: 1); called by every thread of a team, z complete after
   the barrier at the end */
static void groups(loop_t* h, const double* arg, const double* sig, const double* sh, double* lam, double* th, double* wd, double* z, int t, int k) {
    for (int e = 0; e < 2; ++e) for (i64 g = 0; g < (e ? h->M.ng : h->B.ng); ++g) {
        const i64* p = e ? h->M.ptr : h->B.ptr; const i64* idx = (e ? h->M.idx : h->B.idx) + p[g];
        const i64 n = p[g + 1] - p[g], i0 = cut_(n, t, k), i1 = cut_(n, t + 1, k);
        for (i64 i = i0; i < i1; ++i) { h->gv[i] = arg[idx[i]]; if (e) h->gs[i] = sig ? sig[idx[i]] : 1.0; }
        if (e) max_group(&h->M, g, h->gv, h->gs, th + g, h->gz, h->part, t, k);
        else budget_group(&h->B, g, h->gv, sh + p[g], lam + g, h->gz, h->part, t, k);
        for (i64 i = i0; i < i1; ++i) z[idx[i]] = h->gz[i];
        BARRIER
    }
    for (i64 g = cut_(h->W.ng, t, k); g < cut_(h->W.ng, t + 1, k); ++g) {        /* short groups: each by one thread */
        const span_t* w = &h->W; const i64 a = w->ptr[g];
        wd[g] = span_prox(w->ptr[g + 1] - a - 1, w->idx + a, w->sg + a, w->b + a, w->c[g], w->least[g], w->most[g], arg, NULL, sig, z);
    }
    BARRIER
}
/* prox of all rows with unit weights, multipliers of the groups in lam, th, wd; curv may be NULL */
void ra_loop_prox(void* v, const double* arg, double* lam, double* th, double* wd, double* z, double* curv) {
    loop_t* h = (loop_t*)v; const pwq_t* f = &h->f;
    ra_prox(f->m, f->ptr, f->b, f->G, f->S, f->lo, f->hi, arg, NULL, z, curv);
    if (h->B.ng || h->M.ng || h->W.ng) {
#pragma omp parallel num_threads(threads_for(8.0 * h->m))
        groups(h, arg, NULL, h->B.vol, lam, th, wd, z, omp_get_thread_num(), omp_get_num_threads());
    }
}
/* one PDHG step:  ut = u - S^-1 (H u + c + K'y),  vt = K ut,  w = y + s (2 vt - v),  z = prox at w / (s Dr),  yt = w - s Dr z;
   called by every thread of a team */
static void step(loop_t* h, int t, int k) {
    const i64 q = h->q, ne = h->ne;
    const int grouped = h->B.ng || h->M.ng || h->W.ng;
    const double* e = h->te + ne;
    i64 lo, hi;
    share(&h->Tt, k, t, &lo, &hi);
    for (i64 i = lo; i < hi; ++i) h->te[i] = row_dot(&h->Tt, i, h->y);
    BARRIER
    share(&h->At, k, t, &lo, &hi);
    for (i64 j = lo; j < hi; ++j) h->g[j] = row_dot(&h->At, j, h->te) + e[j] + h->c[j];
    BARRIER
    symmetric_add(&h->H, h->Hd, q, h->u, h->g, h->priv, t, k);
    BARRIER
    lo = cut_(q, t, k); hi = cut_(q, t + 1, k);
    const int single = h->chol->single;
    if (single) for (i64 j = lo; j < hi; ++j) h->f32[j] = (float)h->g[j]; else for (i64 j = lo; j < hi; ++j) h->d[j] = h->g[j];
    BARRIER
    if (single) solve32(h->chol, h->f32, h->t32, t, k); else solve64(h->chol, h->d, h->t64, t, k);
    for (i64 j = lo; j < hi; ++j) h->te[ne + j] = h->ut[j] = h->u[j] - (single ? (double)h->f32[j] : h->d[j]);
    BARRIER
    share(&h->A, k, t, &lo, &hi);
    for (i64 i = lo; i < hi; ++i) h->te[i] = row_dot(&h->A, i, h->ut);
    BARRIER
    share(&h->T, k, t, &lo, &hi);
    for (i64 i = lo; i < hi; ++i) {
        double vt = row_dot(&h->T, i, h->te), s = h->s[i], sd = s * h->Dr[i], w = h->y[i] + s * (2.0 * vt - h->v[i]), a = w / sd;
        int seg, kink; double z = pwq_prox(&h->f, i, a, s * h->Dr2[i], &seg, &kink);
        h->vt[i] = vt; h->w[i] = w; h->z[i] = z; h->yt[i] = w - sd * z;
        if (grouped) { h->arg[i] = a; h->sig[i] = s * h->Dr2[i]; }
    }
    BARRIER
    if (!grouped) return;
    groups(h, h->arg, h->sig, h->sh, h->lam, h->th, h->wd, h->z, t, k);
    const i64 *id[3] = {h->B.idx, h->M.idx, h->W.idx}, *pt[3] = {h->B.ptr, h->M.ptr, h->W.ptr}, ng[3] = {h->B.ng, h->M.ng, h->W.ng};
    for (int b = 0; b < 3; ++b) {
        const i64 *idx = id[b], n = ng[b] ? pt[b][ng[b]] : 0;
        for (i64 l = cut_(n, t, k); l < cut_(n, t + 1, k); ++l) { i64 i = idx[l]; h->yt[i] = h->w[i] - h->s[i] * h->Dr[i] * h->z[i]; }
    }
    BARRIER
}
static int small_solve(int n, double* a, double* b) {
    for (int k = 0; k < n; ++k) {
        int p = k; for (int i = k + 1; i < n; ++i) if (fabs(a[i * n + k]) > fabs(a[p * n + k])) p = i;
        if (!(fabs(a[p * n + k]) > 0.0)) return 0;
        if (p != k) { for (int j = 0; j < n; ++j) { double t = a[k * n + j]; a[k * n + j] = a[p * n + j]; a[p * n + j] = t; } double t = b[k]; b[k] = b[p]; b[p] = t; }
        for (int i = k + 1; i < n; ++i) { double f = a[i * n + k] / a[k * n + k]; for (int j = k; j < n; ++j) a[i * n + j] -= f * a[k * n + j]; b[i] -= f * b[k]; }
    }
    for (int k = n - 1; k >= 0; --k) { for (int j = k + 1; j < n; ++j) b[k] -= a[k * n + j] * b[j]; b[k] /= a[k * n + k]; if (!isfinite(b[k])) return 0; }
    return 1;
}
/* the next point: F(x) = x + rho (T x - x), combined with the last ones so that the combined residual (in the metric of the
   step) is smallest; if an accelerated point turns out worse than the one before, the plain step from there is taken */
static void accelerate(loop_t* h, int t, int k) {
    const i64 q = h->q, m = h->m; const int aa = h->aa, w = aa + 2; const double rho = h->rho;
    SINGLE
    { h->col = 1 - h->col; memset(h->part, 0, (size_t)k * PW * 8); h->nh = h->hist ? MIN(h->n + 1, aa) : 0; }
    double **Fn = h->F[1 - h->cur], **Fo = h->F[h->cur];
    double *rc = h->R + (i64)(aa + h->col) * m, *rp = h->R + (i64)(aa + 1 - h->col) * m;
    const int hist = h->hist, j = h->n % aa, nh = h->nh;
    double* gam = h->gam;
    for (i64 i = cut_(q, t, k); i < cut_(q, t + 1, k); ++i) { double f = h->u[i] + rho * (h->ut[i] - h->u[i]); if (hist) h->BU[j * q + i] = f - Fo[0][i]; Fn[0][i] = f; }
    const i64 lo = cut_(m, t, k), hi = cut_(m, t + 1, k);
    double *pp = h->part + (size_t)t * PW, *rj = h->R + (i64)j * m;
    for (i64 b0 = lo; b0 < hi; b0 += 2048) {
        i64 b1 = MIN(b0 + 2048, hi);
#pragma omp simd
        for (i64 i = b0; i < b1; ++i) {
            double sq = sqrt(h->s[i]);
            double fy = h->y[i] + rho * (h->yt[i] - h->y[i]), fv = h->v[i] + rho * (h->vt[i] - h->v[i]);
            double r = sq * (h->vt[i] - h->v[i]) - (h->yt[i] - h->y[i]) / sq;
            if (hist) { rj[i] = r - rp[i]; h->BY[j * m + i] = fy - Fo[1][i]; h->BV[j * m + i] = fv - Fo[2][i]; }
            Fn[1][i] = fy; Fn[2][i] = fv; rc[i] = r;
        }
        if (hist) {
            for (int a = 0; a < nh; ++a) {
                const double* ra = h->R + (i64)a * m; double x = 0.0, y = 0.0;
#pragma omp simd reduction(+ : x, y)
                for (i64 i = b0; i < b1; ++i) { x += ra[i] * rj[i]; y += ra[i] * rc[i]; }
                pp[a] += x; pp[w + a] += y;
            }
            double z = 0.0;
#pragma omp simd reduction(+ : z)
            for (i64 i = b0; i < b1; ++i) z += rc[i] * rc[i];
            pp[2 * w] += z;
        }
    }
    BARRIER
    SINGLE
    {
        double rn = INFINITY, *GG = h->GG, G[AAMAX * AAMAX];         /* GG: products of the residual differences, only column j is new */
        if (hist) {
            double nn = 0.0;
            for (int a = 0; a < nh; ++a) { double x = 0.0, y = 0.0; for (int r = 0; r < k; ++r) { x += h->part[(size_t)r * PW + a]; y += h->part[(size_t)r * PW + w + a]; } GG[a * w + j] = GG[j * w + a] = x; gam[a] = y; }
            for (int r = 0; r < k; ++r) nn += h->part[(size_t)r * PW + 2 * w];
            rn = sqrt(nn);
            for (int a = 0; a < nh; ++a) for (int b = 0; b < nh; ++b) G[a * nh + b] = GG[a * w + b];
        }
        h->mix = 0;
        if (h->fb && rn > h->rn_prev) { h->u = h->fbp[0]; h->y = h->fbp[1]; h->v = h->fbp[2]; h->hist = 0; h->n = 0; h->fb = 0; }
        else {
            if (hist) h->n++;
            h->hist = 1; h->cur = 1 - h->cur; h->rn_prev = rn; h->fb = 0;
            h->u = Fn[0]; h->y = Fn[1]; h->v = Fn[2];
            if (nh) {
                double tr = 0.0;
                for (int a = 0; a < nh; ++a) tr += G[a * nh + a];
                for (int a = 0; a < nh; ++a) G[a * nh + a] += 1e-10 * tr / nh;
                h->mix = small_solve(nh, G, gam);
            }
        }
    }
    if (!h->mix) return;
    for (int e = 0; e < 3; ++e) {
        const i64 n = e ? m : q, i1 = cut_(n, t + 1, k); const double* B = e == 0 ? h->BU : e == 1 ? h->BY : h->BV; double* x = h->X[e];
        for (i64 b0 = cut_(n, t, k); b0 < i1; b0 += 2048) {
            i64 b1 = MIN(b0 + 2048, i1);
            memcpy(x + b0, Fn[e] + b0, (size_t)(b1 - b0) * 8);
            for (int a = 0; a < nh; ++a) { const double* p = B + (i64)a * n; double ga = gam[a];
#pragma omp simd
                for (i64 i = b0; i < b1; ++i) x[i] -= p[i] * ga; }
        }
    }
    BARRIER
    SINGLE
    {
        h->fbp[0] = Fn[0]; h->fbp[1] = Fn[1]; h->fbp[2] = Fn[2]; h->fb = 1;
        h->u = h->X[0]; h->y = h->X[1]; h->v = h->X[2];
    }
}
/* the fixed-point residual |sqrt(s) (Dr z - vt)| of the last step */
double ra_loop_residual(void* v) {
    loop_t* h = (loop_t*)v; double s = 0.0;
#pragma omp parallel for schedule(static) num_threads(threads_for(3.0 * h->m)) reduction(+ : s)
    for (i64 i = 0; i < h->m; ++i) { double r = h->Dr[i] * h->z[i] - h->vt[i]; s += h->s[i] * r * r; }
    return sqrt(s);
}
/* n iterations: (acceleration, step) with the acceleration left out before the first step when first != 0 */
void ra_loop_run(void* v, int n, int first) {
    loop_t* h = (loop_t*)v;
#pragma omp parallel
    {
        int t = omp_get_thread_num(), k = omp_get_num_threads();
        for (int l = 0; l < n; ++l) { if (l || !first) accelerate(h, t, k); step(h, t, k); }
    }
}

/* ---- vector operations of a restart and of a check (see gram_pdhg.py) ---- */
/* the new split s = a + om b of the weights wt (b: rows with prop, in units of om); rows close to their old weight keep it */
void ra_split_weights(i64 m, const double* wt, const signed char* prop, double om, double lazy, int first, double* a, double* b, double* s) {
    const double hi = exp(lazy), lo = 1.0 / hi;
#pragma omp parallel for schedule(static) num_threads(threads_for(6.0 * m))
    for (i64 i = 0; i < m; ++i) {
        if (!first) { double old = a[i] + om * b[i], r = wt[i] / old; if (r <= hi && r >= lo) { s[i] = old; continue; } }
        a[i] = prop[i] ? 0.0 : wt[i]; b[i] = prop[i] ? wt[i] / om : 0.0;
        s[i] = a[i] + om * b[i];
    }
}
/* d = v - old with changes at the rounding level set to zero, old = old + d; returns the number of nonzeros */
i64 ra_change(i64 n, const double* v, double* old, double* d) {
    i64 c = 0;
#pragma omp parallel for schedule(static) num_threads(threads_for(4.0 * n)) reduction(+ : c)
    for (i64 i = 0; i < n; ++i) { double e = v[i] - old[i]; if (fabs(e) <= 1e-9 * fmax(v[i], old[i])) e = 0.0; d[i] = e; old[i] += e; c += e != 0.0; }
    return c;
}
/* rows that moved between two restarts get the secant slope of their function, in part share, unless fixed[i] */
void ra_secant(i64 m, const double* z, const double* Dr, const double* y, const signed char* cls, const double* s, const signed char* fixed, double om,
               double lo, double hi, double share, int first, double* b0, double* y0, signed char* cls0, double* wnew, signed char* prop) {
#pragma omp parallel for schedule(static) num_threads(threads_for(20.0 * m))
    for (i64 i = 0; i < m; ++i) {
        double b = Dr[i] * z[i];
        if (!first && !fixed[i]) {
            double db = fabs(b - b0[i]), dy = fabs(y[i] - y0[i]);
            if (db > 1e-10 * (1.0 + fabs(b)) || dy > 1e-10 * (1.0 + fabs(y[i]))) {
                double sec = om * fmin(fmax(db > 0.0 ? dy / fmax(db, 1e-300) / om : INFINITY, lo), hi);
                if (cls[i] != cls0[i] || fabs(log(sec / wnew[i])) > 1e-3) { wnew[i] = exp((1.0 - share) * log(s[i]) + share * log(sec)); prop[i] = 0; }
            }
        }
        b0[i] = b; y0[i] = y[i]; cls0[i] = cls[i];
    }
}
/* out: max |log(a / b)|, |sqrt(s) (v - v0)|^2, |(y - y0) / sqrt(s)|^2 */
void ra_moves(i64 m, const double* a, const double* s, const double* v, const double* v0, const double* y, const double* y0, double* out) {
    double t = 0.0, p = 0.0, d = 0.0;
#pragma omp parallel for schedule(static) num_threads(threads_for(8.0 * m)) reduction(max : t) reduction(+ : p, d)
    for (i64 i = 0; i < m; ++i) {
        if (a) { double r = a[i] / s[i]; t = fmax(t, r > 1.0 ? r : 1.0 / r); }
        if (v) { double e = v[i] - v0[i], g = y[i] - y0[i]; p += s[i] * e * e; d += g * g / s[i]; }
    }
    out[0] = a ? log(t) : 0.0; out[1] = p; out[2] = d;
}
/* w = v / Dr + y Dr */
void ra_argument(i64 m, const double* v, const double* y, const double* Dr, double* w) {
#pragma omp parallel for schedule(static) num_threads(threads_for(4.0 * m))
    for (i64 i = 0; i < m; ++i) w[i] = v[i] / Dr[i] + y[i] * Dr[i];
}
/* yt = (w - z) / Dr; out: max |v / Dr - z|, max |v / Dr|, (w - z)'z */
void ra_split_point(i64 m, const double* v, const double* w, const double* z, const double* Dr, double* yt, double* out) {
    double a = 0.0, b = 0.0, d = 0.0;
#pragma omp parallel for schedule(static) num_threads(threads_for(6.0 * m)) reduction(max : a, b) reduction(+ : d)
    for (i64 i = 0; i < m; ++i) { double r = v[i] / Dr[i], h = w[i] - z[i]; a = fmax(a, fabs(r - z[i])); b = fmax(b, fabs(r)); d += h * z[i]; yt[i] = h / Dr[i]; }
    out[0] = a; out[1] = b; out[2] = d;
}
/* the sum of the hinges a e + b e^2, e = (sgn (z_row - t))_+ */
double ra_hinges(i64 n, const i64* row, const double* sgn, const double* t, const double* a, const double* b, const double* z) {
    double f = 0.0;
#pragma omp parallel for schedule(static) num_threads(threads_for(6.0 * n)) reduction(+ : f)
    for (i64 k = 0; k < n; ++k) { double e = fmax(sgn[k] * (z[row[k]] - t[k]), 0.0); f += e * (a[k] + b[k] * e); }
    return f;
}

/* ---- row weights (see gram_pdhg.py) ---- */
void ra_class_weights(i64 m, const double* cv, const signed char* ovr, const double* dr2, double om, int init, double llo, double lhi, double gamma,
                      double smax, signed char* seen, signed char* cls, double* nflip, double* curv, double* wnew, signed char* prop) {
#pragma omp parallel for schedule(static) num_threads(threads_for(20.0 * m))
    for (i64 i = 0; i < m; ++i) {
        signed char c = ovr[i] >= 0 ? ovr[i] : (cv[i] < 0.0 ? 2 : (cv[i] > 0.0 ? 1 : 0));
        int change = (!init ? (c == seen[i]) : 1) && c != cls[i];
        if (!init && change) nflip[i] += 1.0;
        if (change) cls[i] = c;
        if (c == 1) curv[i] = cv[i] / dr2[i];
        seen[i] = c;
        double L = llo;
        if (cls[i] == 2) L = lhi;
        else if (cls[i] == 1) { L = log(curv[i] / om); L = L < llo ? llo : (L > lhi ? lhi : L); }
        double nw = om * exp(pow(gamma, nflip[i]) * L);
        nw = nw < smax ? nw : smax;
        wnew[i] = nw; prop[i] = nw < smax && (cls[i] != 1 || L <= llo || L >= lhi);
    }
}
