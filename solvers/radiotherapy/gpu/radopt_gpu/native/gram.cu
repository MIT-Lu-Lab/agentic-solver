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

/* S += A' diag(w) A as native code, for the clusters of rows and the single rows of gram.py (ClusterGram).

   A cluster of n rows is a dense block D (n x nu, by rows) on the columns U that its rows reach.  Its part of S is a
   symmetric rank-n update of size nu, added to the triangle of S in one go (the targets are distinct).  Rows of positive and
   of negative weight take one update each.  A cluster with few rows of nonzero weight leaves them to the outer products of
   single rows, if the cost model says so. */
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fail(int e, int line) {
    fprintf(stderr, "radopt_gpu: CUDA library error %d at gram.cu:%d%s\n", e, line, e == (int)cudaErrorMemoryAllocation ? " (out of device memory)" : "");
    abort();
}
#define CK(x) do { int e_ = (int)(x); if (e_) fail(e_, __LINE__); } while (0)
#define TPB 256
#define GRID(n) (int)(((n) + TPB - 1) / TPB)
#define THREAD ((long long)blockIdx.x * blockDim.x + threadIdx.x)

/* one thread per stored entry; take: the rows that take part (NULL: all) */
__global__ void g_rows(long long nnz, int q, const int* rowidx, const long long* rowptr, const int* col, const double* val, const int* sel, const char* take,
                       const double* w, double* S) {
    long long k = THREAD;
    if (k >= nnz) return;
    int r = rowidx[k];
    if (take && !take[r]) return;
    double wr = w[sel ? sel[r] : r];
    if (wr == 0.0) return;
    double a = wr * val[k], *Si = S + (long long)col[k] * q;
    for (long long j = k, end = rowptr[r + 1]; j < end; ++j) atomicAdd(Si + col[j], a * val[j]);
}
__global__ void g_pick(int n, const int* sel, const double* w, double* o) { long long i = THREAD; if (i < n) o[i] = w[sel[i]]; }
/* the rows idx[] of D times the roots of their weights */
__global__ void g_scale(int n, int nu, const int* idx, const double* w, const double* D, double* R) {
    long long t = THREAD;
    if (t >= (long long)n * nu) return;
    int i = idx[t / nu];
    R[t] = D[(long long)i * nu + t % nu] * sqrt(fabs(w[i]));
}
/* a thread per entry of the triangle b >= a: the rows of its lower half fill up those of the upper half to a rectangle */
__global__ void g_scatter(int nu, int q, const int* U, const double* T, double* S) {
    long long t = THREAD, N = nu + (nu & 1);
    if (t >= N / 2 * (N + 1)) return;
    long long i = t / (N + 1), j = t % (N + 1), a = j > i ? i : N - 1 - i, b = j > i ? j - 1 : N - 1 - j;
    if (b >= nu) return;
    S[(long long)U[a] * q + U[b]] += T[a * nu + b];
}

/* the lower triangle (by rows) from the upper one */
__global__ void g_mirror(int q, double* S) {
    long long t = THREAD;
    if (t >= (long long)q * q) return;
    long long i = t / q, j = t % q;
    if (j > i) S[j * q + i] = S[t];
}

typedef struct { long long nnz; const int *rowidx, *col; const long long* rowptr; const double* val; } rows_t;
typedef struct { int first, n, nu; const int* U; const double* D; } cluster_t;      /* U NULL: D has all q columns */
typedef struct {
    int q, nsel, ncl; cluster_t* cl;
    const int* sel; double* work;            /* the rows in clusters, and the outer products of each */
    rows_t rest, single;                     /* the other rows of A; the rows of the clusters, one by one */
    double atomic, syrk, scatter, launch;    /* the cost model */
    double *wd, *wh; int *idx, *hidx; char *take, *htake;
    cublasHandle_t bl;
} gram_t;

extern "C" {
void* gr_new(int q, int nsel, const int* sel, const double* work, int ncl, const int* n, const int* nu, const void* const* U, const void* const* D,
             const long long* nnz, const void* const* rows, const double* rates) {
    gram_t* h = (gram_t*)calloc(1, sizeof(gram_t));
    h->q = q; h->nsel = nsel; h->ncl = ncl; h->sel = sel;
    rows_t* r[2] = {&h->rest, &h->single};
    for (int k = 0; k < 2; ++k) {
        r[k]->nnz = nnz[k]; r[k]->rowidx = (const int*)rows[4 * k]; r[k]->rowptr = (const long long*)rows[4 * k + 1];
        r[k]->col = (const int*)rows[4 * k + 2]; r[k]->val = (const double*)rows[4 * k + 3];
    }
    h->atomic = rates[0]; h->syrk = rates[1]; h->scatter = rates[2]; h->launch = rates[3];
    if (nsel) {
        h->work = (double*)malloc(nsel * sizeof(double)); memcpy(h->work, work, nsel * sizeof(double));
        h->cl = (cluster_t*)calloc(ncl, sizeof(cluster_t));
        for (int k = 0, f = 0; k < ncl; f += n[k++]) h->cl[k] = (cluster_t){f, n[k], nu[k], (const int*)U[k], (const double*)D[k]};
        CK(cudaMalloc(&h->wd, nsel * sizeof(double))); CK(cudaMalloc(&h->idx, nsel * sizeof(int))); CK(cudaMalloc(&h->take, nsel));
        CK(cudaMallocHost(&h->wh, nsel * sizeof(double))); CK(cudaMallocHost(&h->hidx, nsel * sizeof(int))); CK(cudaMallocHost(&h->htake, nsel));
        CK(cublasCreate(&h->bl));
    }
    return h;
}
void gr_free(void* v) {
    gram_t* h = (gram_t*)v;
    if (!h) return;
    if (h->nsel) {
        CK(cublasDestroy(h->bl)); CK(cudaFree(h->wd)); CK(cudaFree(h->idx)); CK(cudaFree(h->take));
        CK(cudaFreeHost(h->wh)); CK(cudaFreeHost(h->hidx)); CK(cudaFreeHost(h->htake));
    }
    free(h->work); free(h->cl); free(h);
}
/* adds to the upper triangle (by rows) of S; R, T: work space for the largest scaled block and the largest triangle */
void gr_add(void* v, const double* w, double* S, double* R, double* T) {
    gram_t* h = (gram_t*)v; const int q = h->q;
    if (h->nsel) {
        g_pick<<<GRID(h->nsel), TPB>>>(h->nsel, h->sel, w, h->wd);
        CK(cudaMemcpy(h->wh, h->wd, h->nsel * sizeof(double), cudaMemcpyDeviceToHost));       /* also ends the work of the last call */
    }
    if (h->rest.nnz) g_rows<<<GRID(h->rest.nnz), TPB>>>(h->rest.nnz, q, h->rest.rowidx, h->rest.rowptr, h->rest.col, h->rest.val, NULL, NULL, w, S);
    if (!h->nsel) { CK(cudaGetLastError()); return; }
    int* np = (int*)malloc(2 * h->ncl * sizeof(int)), any = 0;
    memset(h->htake, 0, h->nsel);
    for (int k = 0; k < h->ncl; ++k) {       /* positive rows from the front, negative ones from the back */
        const cluster_t* c = &h->cl[k]; const double* wh = h->wh + c->first; int *x = h->hidx + c->first, a = 0, b = 0; double work = 0.0;
        for (int i = 0; i < c->n; ++i) if (wh[i] != 0.0) { if (wh[i] > 0.0) x[a++] = i; else x[c->n - ++b] = i; work += h->work[c->first + i]; }
        const double u = c->nu;
        if (a + b && a + b < c->n && work / h->atomic < (a + b) * u * u / h->syrk + (c->U ? 0.5 * u * u / h->scatter : 0.0) + h->launch) {
            for (int i = 0; i < c->n; ++i) h->htake[c->first + i] = wh[i] != 0.0;
            a = b = 0; any = 1;
        }
        np[2 * k] = a; np[2 * k + 1] = b;
    }
    CK(cudaMemcpyAsync(h->idx, h->hidx, h->nsel * sizeof(int), cudaMemcpyHostToDevice, 0));
    for (int k = 0; k < h->ncl; ++k) {
        const cluster_t* c = &h->cl[k]; int fresh = 1;
        for (int sgn = 0; sgn < 2; ++sgn) {
            const int n = np[2 * k + sgn];
            if (!n) continue;
            g_scale<<<GRID((long long)n * c->nu), TPB>>>(n, c->nu, h->idx + c->first + (sgn ? c->n - n : 0), h->wd + c->first, c->D, R);
            const double al = sgn ? -1.0 : 1.0, be = c->U && fresh ? 0.0 : 1.0;
            CK(cublasDsyrk(h->bl, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, c->nu, n, &al, R, c->nu, &be, c->U ? T : S, c->nu));
            fresh = 0;
        }
        if (c->U && !fresh) { const long long N = c->nu + (c->nu & 1); g_scatter<<<GRID(N / 2 * (N + 1)), TPB>>>(c->nu, q, c->U, T, S); }
    }
    if (any) {
        CK(cudaMemcpyAsync(h->take, h->htake, h->nsel, cudaMemcpyHostToDevice, 0));
        g_rows<<<GRID(h->single.nnz), TPB>>>(h->single.nnz, q, h->single.rowidx, h->single.rowptr, h->single.col, h->single.val, h->sel, h->take, w, S);
    }
    free(np);
    CK(cudaGetLastError());
}
void gr_mirror(int q, double* S) { g_mirror<<<GRID((long long)q * q), TPB>>>(q, S); CK(cudaGetLastError()); }
}
