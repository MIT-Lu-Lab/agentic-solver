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

/* The iteration of the Gram-metric PDHG as native code: one step (primal half, product with K, dual half) and the
   Anderson update (with the solve by a Cholesky factor or by conjugate gradients), on device arrays that the caller
   (native_loop.py) owns.

   Matrices are CSR with 32-bit indices; dense blocks are passed with their storage order. */
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <cusolverDn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>

#include "dual_step.inc"                   /* pwq_dual, maxg_dual, budget_dual; defines BD */

/* errors of the CUDA libraries are fatal; an exhausted device memory says so */
static void fail(int e, const char* file, int line) {
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    if (e == (int)cudaErrorMemoryAllocation)
        fprintf(stderr, "radopt_gpu: out of device memory (%.1f of %.1f GB free) at %s:%d\n", f / 1e9, t / 1e9, file, line);
    else fprintf(stderr, "radopt_gpu: CUDA library error %d at %s:%d\n", e, file, line);
    abort();
}
#define CK(x) do { int e_ = (int)(x); if (e_) fail(e_, "loop.cu", __LINE__); } while (0)
#define TPB 256
#define GRID(n) (((n) + TPB - 1) / TPB)
#define AAMAX 32
#define NMAT 5                               /* K, K', H and, with the factored form, A_r and A_r' */
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

typedef struct { double g[AAMAX]; } gam_t;

/* y = A x for a CSR matrix, a warp per row: the lanes take the entries of the row in turn and add up their sums.  For
   the matrices here (rows of tens to thousands of entries, x in the cache) this is one launch that reads the matrix
   once; the library routine is as fast only on the large matrices. */
__global__ void k_csrvec(int rows, const int* ptr, const int* col, const double* val, const double* x, double* y, int add) {
    long long gid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    int r = (int)(gid >> 5), lane = (int)(gid & 31);
    if (r >= rows) return;
    double s = 0.0;
    int e = ptr[r + 1];
    for (int k = ptr[r] + lane; k < e; k += 32) s += val[k] * x[col[k]];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) y[r] = add ? y[r] + s : s;
}

/* y = T [d; u]: a column below nr reads d, another one u.  Almost every row has one to three entries: a thread per
   row; the rows of more than TLONG entries are listed and get a warp each (k_tfwd_long). */
#define TLONG 32
__global__ void k_tfwd(int rows, const int* ptr, const int* col, const double* val, int nr, const double* d, const double* u, double* y) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    int b = ptr[r], e = ptr[r + 1];
    if (e - b > TLONG) return;
    double s = 0.0;
    for (int k = b; k < e; ++k) { int c = col[k]; s += val[k] * (c < nr ? d[c] : u[c - nr]); }
    y[r] = s;
}
__global__ void k_tfwd_long(int nl, const int* list, const int* ptr, const int* col, const double* val, int nr, const double* d, const double* u, double* y) {
    long long gid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    int w = (int)(gid >> 5), lane = (int)(gid & 31);
    if (w >= nl) return;
    int r = list[w];
    double s = 0.0;
    int e = ptr[r + 1];
    for (int k = ptr[r] + lane; k < e; k += 32) { int c = col[k]; s += val[k] * (c < nr ? d[c] : u[c - nr]); }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) y[r] = s;
}

/* T'y: the first nr entries into t, the others into out; short and long rows as above */
__global__ void k_tbwd(int rows, const int* ptr, const int* col, const double* val, const double* y, int nr, double* t, double* out) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    int b = ptr[r], e = ptr[r + 1];
    if (e - b > TLONG) return;
    double s = 0.0;
    for (int k = b; k < e; ++k) s += val[k] * y[col[k]];
    if (r < nr) t[r] = s; else out[r - nr] = s;
}
__global__ void k_tbwd_long(int nl, const int* list, const int* ptr, const int* col, const double* val, const double* y, int nr, double* t, double* out) {
    long long gid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    int w = (int)(gid >> 5), lane = (int)(gid & 31);
    if (w >= nl) return;
    int r = list[w];
    double s = 0.0;
    int e = ptr[r + 1];
    for (int k = ptr[r] + lane; k < e; k += 32) s += val[k] * y[col[k]];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) { if (r < nr) t[r] = s; else out[r - nr] = s; }
}

__global__ void k_rhs(int n, const double* hu, const double* cg, const double* kty, const double* mug, const double* d, double* rhs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double a = __dadd_rn(hu[i], cg[i]);
    double b = mug ? __dadd_rn(kty[i], __dmul_rn(mug[i], d[0])) : kty[i];
    rhs[i] = __dadd_rn(a, b);
}
__global__ void k_sub(int n, const double* a, const double* b, double* o) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = a[i] - b[i];
}
__global__ void k_axpy1(int n, const double* a, const double* d, double* y) {        /* y += a d[0] */
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __dadd_rn(y[i], __dmul_rn(a[i], d[0]));
}
__global__ void k_aa_q(int n, const double* u, const double* ut, double rho, double* fu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) fu[i] = __dadd_rn(u[i], __dmul_rn(rho, ut[i] - u[i]));
}
__global__ void k_aa_qd(int n, const double* u, const double* ut, double rho, const double* fu0, double* fu, double* dfu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double f = __dadd_rn(u[i], __dmul_rn(rho, ut[i] - u[i]));
    fu[i] = f; dfu[i] = f - fu0[i];
}
__global__ void k_aa_m(int n, const double* y, const double* yt, const double* v, const double* vt, const double* sq, double rho,
                       double* fy, double* fv, double* rr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    fy[i] = __dadd_rn(y[i], __dmul_rn(rho, yt[i] - y[i]));
    fv[i] = __dadd_rn(v[i], __dmul_rn(rho, vt[i] - v[i]));
    rr[i] = __dsub_rn(__dmul_rn(sq[i], vt[i] - v[i]), (yt[i] - y[i]) / sq[i]);
}
__global__ void k_aa_md(int n, const double* y, const double* yt, const double* v, const double* vt, const double* sq, double rho,
                        const double* r0, const double* fy0, const double* fv0, double* fy, double* fv, double* rr,
                        double* dr, double* dfy, double* dfv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double a = __dadd_rn(y[i], __dmul_rn(rho, yt[i] - y[i]));
    double b = __dadd_rn(v[i], __dmul_rn(rho, vt[i] - v[i]));
    double r = __dsub_rn(__dmul_rn(sq[i], vt[i] - v[i]), (yt[i] - y[i]) / sq[i]);
    fy[i] = a; fv[i] = b; rr[i] = r;
    dr[i] = r - r0[i]; dfy[i] = a - fy0[i]; dfv[i] = b - fv0[i];
}
__global__ void k_aa_c1(long long n, const double* f, const double* B, gam_t g, int nh, double* o) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    double a = f[i];
    for (int j = 0; j < nh; ++j) a -= B[(long long)j * n + i] * g.g[j];
    o[i] = a;
}
__global__ void k_aa_c2(long long n, const double* f1, const double* f2, const double* B1, const double* B2, gam_t g, int nh,
                        double* o1, double* o2) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    double a = f1[i], b = f2[i];
    for (int j = 0; j < nh; ++j) { a -= B1[(long long)j * n + i] * g.g[j]; b -= B2[(long long)j * n + i] * g.g[j]; }
    o1[i] = a; o2[i] = b;
}

/* ---- the convergence check (GramPDHG's own residuals): block partials on the device, added up on the host ---- */
#define TREE_SUM(a) for (int h_ = TPB / 2; h_ > 0; h_ >>= 1) { if (tid < h_) a[tid] += a[tid + h_]; __syncthreads(); }
#define TREE_MAX(a) for (int h_ = TPB / 2; h_ > 0; h_ >>= 1) { if (tid < h_) a[tid] = fmax(a[tid], a[tid + h_]); __syncthreads(); }

__global__ void k_scale(int n, const double* a, const double* d, double* o) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = a[i] * d[i];
}
/* arg = vt / Dr + yt Dr: the point of the prox in row units */
__global__ void k_kkt_arg(int n, const double* vt, const double* yt, const double* dr, double* arg) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) arg[i] = __dadd_rn(__dmul_rn(yt[i], dr[i]), vt[i] / dr[i]);
}
__global__ void k_div(int n, const double* a, const double* d, double* o) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = a[i] / d[i];
}
/* g = H u + c + K~'yh / Dc; per block: max |g|, max |K'y|, max |H u|, sum u H u, sum c u */
__global__ void k_kkt_q(int n, const double* u, const double* hu, const double* c0, const double* ktr, const double* mug, const double* d,
                        const double* dc, double* part, int nb) {
    __shared__ double a0[TPB], a1[TPB], a2[TPB], a3[TPB], a4[TPB];
    int tid = threadIdx.x, i = blockIdx.x * blockDim.x + tid;
    double g = 0.0, kt = 0.0, h = 0.0, uh = 0.0, cu = 0.0;
    if (i < n) {
        kt = (mug ? __dadd_rn(ktr[i], __dmul_rn(mug[i], d[0])) : ktr[i]) / dc[i];
        h = hu[i];
        g = __dadd_rn(__dadd_rn(h, c0[i]), kt);
        uh = __dmul_rn(u[i], h); cu = __dmul_rn(c0[i], u[i]);
    }
    a0[tid] = fabs(g); a1[tid] = fabs(kt); a2[tid] = fabs(h); a3[tid] = uh; a4[tid] = cu;
    __syncthreads();
    TREE_MAX(a0) TREE_MAX(a1) TREE_MAX(a2) TREE_SUM(a3) TREE_SUM(a4)
    if (tid == 0) { int b = blockIdx.x; part[b] = a0[0]; part[nb + b] = a1[0]; part[2 * nb + b] = a2[0]; part[3 * nb + b] = a3[0]; part[4 * nb + b] = a4[0]; }
}
/* per block: max |r - z|, max |r|, sum yh z, sum quad z^2 with r = vt / Dr */
__global__ void k_kkt_m(int n, const double* vt, const double* dr, const double* z, const double* yh, const double* quad, double* part, int nb) {
    __shared__ double a0[TPB], a1[TPB], a2[TPB], a3[TPB];
    int tid = threadIdx.x, i = blockIdx.x * blockDim.x + tid;
    double p = 0.0, r = 0.0, yz = 0.0, qz = 0.0;
    if (i < n) {
        r = vt[i] / dr[i];
        p = fabs(r - z[i]); yz = __dmul_rn(yh[i], z[i]); qz = __dmul_rn(__dmul_rn(quad[i], z[i]), z[i]);
        r = fabs(r);
    }
    a0[tid] = p; a1[tid] = r; a2[tid] = yz; a3[tid] = qz;
    __syncthreads();
    TREE_MAX(a0) TREE_MAX(a1) TREE_SUM(a2) TREE_SUM(a3)
    if (tid == 0) { int b = blockIdx.x; part[b] = a0[0]; part[nb + b] = a1[0]; part[2 * nb + b] = a2[0]; part[3 * nb + b] = a3[0]; }
}
/* the hinge terms a e + b e^2, e = (sgn (z_row - t))_+ */
__global__ void k_kkt_h(long long n, const long long* row, const double* sgn, const double* t, const double* a, const double* b, const double* z, double* part) {
    __shared__ double a0[TPB];
    int tid = threadIdx.x; long long k = blockIdx.x * (long long)blockDim.x + tid;
    double v = 0.0;
    if (k < n) {
        double e = fmax(sgn[k] * (z[row[k]] - t[k]), 0.0);
        v = __dadd_rn(__dmul_rn(a[k], e), __dmul_rn(__dmul_rn(b[k], e), e));
    }
    a0[tid] = v;
    __syncthreads();
    TREE_SUM(a0)
    if (tid == 0) part[blockIdx.x] = a0[0];
}
/* c max(0, max_i s_i (z_i - b_i)) of every max-type group */
__global__ void k_kkt_mx(const long long* ptr, const long long* idx, const double* sg, const double* b, const double* c, const double* z, double* part) {
    __shared__ double a0[TPB];
    int g = blockIdx.x, tid = threadIdx.x;
    double v = 0.0;
    for (long long k = ptr[g] + tid; k < ptr[g + 1]; k += TPB) v = fmax(v, sg[k] * (z[idx[k]] - b[k]));
    a0[tid] = v;
    __syncthreads();
    TREE_MAX(a0)
    if (tid == 0) part[g] = c[g] * a0[0];
}

/* the same for a matrix of few long rows (K'): a block of threads per row */
#define RB 128
__global__ void k_csrblk(int rows, const int* ptr, const int* col, const double* val, const double* x, double* y, int add) {
    __shared__ double sa[RB];
    int r = blockIdx.x, tid = threadIdx.x;
    double s = 0.0;
    int e = ptr[r + 1];
    for (int k = ptr[r] + tid; k < e; k += RB) s += val[k] * x[col[k]];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if ((tid & 31) == 0) sa[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) { double a = 0.0; for (int w = 0; w < RB / 32; ++w) a += sa[w]; y[r] = add ? y[r] + a : a; }
}


typedef struct { int n, K; long long o; const double *B, *G, *S, *lo, *hi; } set_t;
typedef struct { int j0, j1; const double* D; } blk_t;       /* a diagonal block of the factor: its columns and its inverse */

typedef struct {
    int q, m, aa, rank1;
    double rho, aa_safe;
    cusparseHandle_t sp; cublasHandle_t bl;
    cusparseSpMatDescr_t mat[NMAT]; const int *mptr[NMAT], *mcol[NMAT]; const double* mval[NMAT]; long long mnnz[NMAT]; int custom[NMAT];
    int mrows[NMAT], mcols[NMAT];
    cusparseDnVecDescr_t vx[NMAT], vy[NMAT];
    int nblk32; float *y32, *t32, *fc;      /* the metric in single precision */
    double* fG; float *r32, *rdinv32;                        /* the factor of ml_factor, and its copy rounded to single precision */
    struct { int j0, j1; const float *D, *B; } blk32[64];
    int fact, fnr; const int *tptr, *tcol, *ttptr, *ttcol; const double *tval, *ttval; double *fd, *ft;   /* K = T [A_r; I]; fact: bit 0 for K, bit 1 for K' */
    int tnl, ttnl; const int *tlong, *ttlong;                /* the long rows of T and T' */
    void* spbuf;
    const double *cg, *akg, *mug, *s, *sdr, *sig, *sq;
    const double* bud_vsh;                    /* shifts of the budget rows: vol / relative weight (the volumes by default) */
    int nblk; blk_t blk[256];
    int nset; set_t set[8];
    int bud_ng; const long long *bud_ptr, *bud_idx; const double *bud_vol, *bud_t, *bud_cap, *bud_L; double* bud_lam; int* bud_nit;
    int mx_ng; const long long *mx_ptr, *mx_idx; const double *mx_sg, *mx_b, *mx_c; double* mx_th; int* mx_nit;
    double *ut, *yt, *vt, *w, *z;                       /* outputs of a step, owned by the caller */
    double *F[2][3], *P[3], *A[3];                      /* F(z) (two sets), the point set by the caller, the accelerated point */
    double *R, *B0, *B1, *B2, *Gd, *hu, *kty, *rhs, *t1, *dc;
    double *u, *y, *v;                                  /* the current point */
    int cur, hist, n, c, has_fb;
    double rn_prev;
    double* fb[3];
    long long acc, rej;
    double Gh[(AAMAX + 2) * (AAMAX + 2)];
    /* the check */
    cusparseSpMatDescr_t h0; cusparseDnVecDescr_t h0x, h0y;
    const double *dc_, *dr, *c0, *quad, *zeros, *ones, *hsgn, *ht, *ha, *hb; const long long* hrow; long long nhinge;
    double *k_lam, *k_th; int *k_nit;
    double *arg, *wk, *zk, *yh, *ys, *uo, *hu0, *ktr, *part; double* hpart; int nbq, nbm, nbh; size_t npart;
    double *gsc, *gsc2;                                 /* scratch of the group kernels */
    cusolverDnHandle_t so; double* fwork; int flwork; int* finfo; double *dinv, *iwork, **iptr;
    int bud_nb, mx_nb; const long long *bud_bk0, *bud_bk1, *bud_gp, *mx_bk0, *mx_bk1, *mx_gp; const int *bud_bg, *mx_bg; double *bud_part, *mx_part;
} ml_t;

static double* dalloc(size_t n) { double* p; CK(cudaMalloc(&p, (n ? n : 1) * sizeof(double))); CK(cudaMemset(p, 0, (n ? n : 1) * sizeof(double))); return p; }

extern "C" {

void* ml_create(int q, int m, int aa, double rho, double aa_safe) {
    ml_t* h = (ml_t*)calloc(1, sizeof(ml_t));
    if (aa > AAMAX || aa < 0) { fprintf(stderr, "loop.cu: memory %d not supported\n", aa); abort(); }
    h->q = q; h->m = m; h->aa = aa; h->rho = rho; h->aa_safe = aa_safe;
    CK(cusparseCreate(&h->sp)); CK(cublasCreate(&h->bl));
    CK(cublasSetPointerMode(h->bl, CUBLAS_POINTER_MODE_DEVICE));
    if (aa) {                                             /* aa = 0: no Anderson step */
        for (int s = 0; s < 2; ++s) { h->F[s][0] = dalloc(q); h->F[s][1] = dalloc(m); h->F[s][2] = dalloc(m); }
        h->P[0] = dalloc(q); h->P[1] = dalloc(m); h->P[2] = dalloc(m);
        h->A[0] = dalloc(q); h->A[1] = dalloc(m); h->A[2] = dalloc(m);
        h->R = dalloc((size_t)m * (aa + 2)); h->B0 = dalloc((size_t)q * aa); h->B1 = dalloc((size_t)m * aa); h->B2 = dalloc((size_t)m * aa);
        h->Gd = dalloc((size_t)(aa + 2) * (aa + 2));
    }
    h->hu = dalloc(q); h->kty = dalloc(q); h->rhs = dalloc(q); h->t1 = dalloc(q);
    h->dc = dalloc(8); h->gsc = dalloc(m); h->gsc2 = dalloc(m);
    double c[8] = {1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    CK(cudaMemcpy(h->dc, c, sizeof(c), cudaMemcpyHostToDevice));
    h->rn_prev = INFINITY;
    return h;
}

/* which: 0 K (m x q), 1 K' (q x m), 2 H (q x q); 3 A_r, 4 A_r' through ml_factored */
void ml_matrix(void* hv, int which, int rows, int cols, long long nnz, void* indptr, void* indices, void* data) {
    ml_t* h = (ml_t*)hv;
    h->mrows[which] = rows; h->mcols[which] = cols;
    h->mptr[which] = (const int*)indptr; h->mcol[which] = (const int*)indices; h->mval[which] = (const double*)data; h->mnnz[which] = nnz;
    h->mat[which] = NULL;
    if (nnz == 0) return;
    CK(cusparseCreateCsr(&h->mat[which], rows, cols, nnz, indptr, indices, data, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                         CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
    CK(cusparseCreateDnVec(&h->vx[which], cols, h->dc, CUDA_R_64F));
    CK(cusparseCreateDnVec(&h->vy[which], rows, h->dc, CUDA_R_64F));
}

void ml_vectors(void* hv, const double* cg, const double* akg, const double* mug) {
    ml_t* h = (ml_t*)hv; h->cg = cg; h->akg = akg; h->mug = mug; h->rank1 = akg != NULL;
}
void ml_out(void* hv, double* ut, double* yt, double* vt, double* w, double* z) {
    ml_t* h = (ml_t*)hv; h->ut = ut; h->yt = yt; h->vt = vt; h->w = w; h->z = z;
}
void ml_set(void* hv, int n, int K, long long o, const double* B, const double* G, const double* S, const double* lo, const double* hi) {
    ml_t* h = (ml_t*)hv; set_t* s = &h->set[h->nset++];
    s->n = n; s->K = K; s->o = o; s->B = B; s->G = G; s->S = S; s->lo = lo; s->hi = hi;
}
void ml_budget(void* hv, int ng, const long long* ptr, const long long* idx, const double* vol, const double* t, const double* cap,
               const double* L, double* lam, int* nit, int nb, const long long* bk0, const long long* bk1, const int* bg, const long long* gp, double* part) {
    ml_t* h = (ml_t*)hv;
    h->bud_nb = nb; h->bud_bk0 = bk0; h->bud_bk1 = bk1; h->bud_bg = bg; h->bud_gp = gp; h->bud_part = part;
    h->bud_ng = ng; h->bud_ptr = ptr; h->bud_idx = idx; h->bud_vol = vol; h->bud_vsh = vol; h->bud_t = t; h->bud_cap = cap; h->bud_L = L; h->bud_lam = lam; h->bud_nit = nit;
}
void ml_maxg(void* hv, int ng, const long long* ptr, const long long* idx, const double* sg, const double* b, const double* c, double* th, int* nit,
             int nb, const long long* bk0, const long long* bk1, const int* bg, const long long* gp, double* part) {
    ml_t* h = (ml_t*)hv;
    h->mx_nb = nb; h->mx_bk0 = bk0; h->mx_bk1 = bk1; h->mx_bg = bg; h->mx_gp = gp; h->mx_part = part;
    h->mx_ng = ng; h->mx_ptr = ptr; h->mx_idx = idx; h->mx_sg = sg; h->mx_b = b; h->mx_c = c; h->mx_th = th; h->mx_nit = nit;
}
static void fit_spbuf(ml_t* h) {
    size_t need = 8, sz = 0;
    double one = 1.0, zero = 0.0;
    for (int k = 0; k < NMAT; ++k) {
        if (!h->mat[k]) continue;
        CK(cusparseSpMV_bufferSize(h->sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, h->mat[k], h->vx[k], &zero, h->vy[k], CUDA_R_64F,
                                   CUSPARSE_SPMV_ALG_DEFAULT, &sz));
        if (sz > need) need = sz;
    }
    if (h->h0) {
        CK(cusparseSpMV_bufferSize(h->sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, h->h0, h->h0x, &zero, h->h0y, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, &sz));
        if (sz > need) need = sz;
    }
    if (h->spbuf) CK(cudaFree(h->spbuf));
    CK(cudaMalloc(&h->spbuf, need));
}
void ml_finish(void* hv) { fit_spbuf((ml_t*)hv); }
/* the factored form K = T [A_r; I] (scaled as K): A_r (nr x q) and its transpose, T (m x (nr + q)) and its transpose,
   all CSR; from here on the products with K and K' of the iteration and of the check go through it */
void ml_matrix(void* hv, int which, int rows, int cols, long long nnz, void* indptr, void* indices, void* data);
void ml_factored(void* hv, int nr, long long nnza, void* aptr, void* acol, void* aval, void* atptr, void* atcol, void* atval,
                 void* tptr, void* tcol, void* tval, void* ttptr, void* ttcol, void* ttval, int tnl, void* tlong, int ttnl, void* ttlong) {
    ml_t* h = (ml_t*)hv;
    ml_matrix(hv, 3, nr, h->q, nnza, aptr, acol, aval);
    ml_matrix(hv, 4, h->q, nr, nnza, atptr, atcol, atval);
    h->fnr = nr;
    h->tptr = (const int*)tptr; h->tcol = (const int*)tcol; h->tval = (const double*)tval;
    h->ttptr = (const int*)ttptr; h->ttcol = (const int*)ttcol; h->ttval = (const double*)ttval;
    h->tnl = tnl; h->tlong = (const int*)tlong; h->ttnl = ttnl; h->ttlong = (const int*)ttlong;
    h->fd = dalloc(nr > 0 ? nr : 1); h->ft = dalloc(nr > 0 ? nr : 1);
    fit_spbuf(h);
    h->fact = 3;
}
/* the shifts of the budget rows (vol / relative weight), kept by the caller; NULL: the volumes (Euclidean projection) */
void ml_budget_shift(void* hv, const double* vsh) { ml_t* h = (ml_t*)hv; h->bud_vsh = vsh ? vsh : h->bud_vol; }
void ml_weights(void* hv, const double* s, const double* sdr, const double* sig, const double* sq) {
    ml_t* h = (ml_t*)hv; h->s = s; h->sdr = sdr; h->sig = sig; h->sq = sq;
}
/* the current point (copied) and an empty Anderson history */
void ml_point(void* hv, const double* u, const double* y, const double* v) {
    ml_t* h = (ml_t*)hv;
    CK(cudaMemcpyAsync(h->P[0], u, (size_t)h->q * 8, cudaMemcpyDeviceToDevice, 0));
    CK(cudaMemcpyAsync(h->P[1], y, (size_t)h->m * 8, cudaMemcpyDeviceToDevice, 0));
    CK(cudaMemcpyAsync(h->P[2], v, (size_t)h->m * 8, cudaMemcpyDeviceToDevice, 0));
    h->u = h->P[0]; h->y = h->P[1]; h->v = h->P[2];
    h->hist = 0; h->n = 0; h->has_fb = 0;
}

/* y = M x (add: y += M x) with the stored matrix k */
static void spmv1(ml_t* h, int k, const double* x, double* y, int add) {
    if (!h->mat[k]) { if (!add) CK(cudaMemsetAsync(y, 0, (size_t)h->mrows[k] * 8, 0)); return; }
    if (h->custom[k] == 1) { k_csrvec<<<(unsigned)(((long long)h->mrows[k] * 32 + TPB - 1) / TPB), TPB>>>(h->mrows[k], h->mptr[k], h->mcol[k], h->mval[k], x, y, add); return; }
    if (h->custom[k] == 2) { k_csrblk<<<h->mrows[k], RB>>>(h->mrows[k], h->mptr[k], h->mcol[k], h->mval[k], x, y, add); return; }
    double one = 1.0, zero = 0.0;
    CK(cusparseDnVecSetValues(h->vx[k], (void*)x));
    CK(cusparseDnVecSetValues(h->vy[k], y));
    CK(cusparseSpMV(h->sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, h->mat[k], h->vx[k], add ? &one : &zero, h->vy[k], CUDA_R_64F,
                    CUSPARSE_SPMV_ALG_DEFAULT, h->spbuf));
}
/* the products of the iteration: K and K' through the factored form when there is one */
static void spmv(ml_t* h, int k, const double* x, double* y) {
    const int fact = h->fact;
    if ((fact & 1) && k == 0) {
        spmv1(h, 3, x, h->fd, 0);
        k_tfwd<<<GRID(h->m), TPB>>>(h->m, h->tptr, h->tcol, h->tval, h->fnr, h->fd, x, y);
        if (h->tnl) k_tfwd_long<<<(unsigned)(((long long)h->tnl * 32 + TPB - 1) / TPB), TPB>>>(h->tnl, h->tlong, h->tptr, h->tcol, h->tval, h->fnr, h->fd, x, y);
        return;
    }
    if ((fact & 2) && k == 1) {
        int rows = h->fnr + h->q;
        k_tbwd<<<GRID(rows), TPB>>>(rows, h->ttptr, h->ttcol, h->ttval, x, h->fnr, h->ft, y);
        if (h->ttnl) k_tbwd_long<<<(unsigned)(((long long)h->ttnl * 32 + TPB - 1) / TPB), TPB>>>(h->ttnl, h->ttlong, h->ttptr, h->ttcol, h->ttval, x, h->fnr, h->ft, y);
        spmv1(h, 4, h->ft, y, 1);
        return;
    }
    spmv1(h, k, x, y, 0);
}

/* Cholesky factorization in place and the inverses of its diagonal blocks: G (q x q) holds S in the triangle that is
   the lower one by columns (the upper one by rows) and is overwritten by the factor.  One block up to `single` columns,
   blocks of blk beyond; the inverse of a diagonal block goes to a buffer of this object (invert_lower), the blocks
   below the diagonal are used where they are.  Returns the info of the factorization (0: done). */
__global__ void k_eye(int n, double* D) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < (long long)n * n) D[i] = (i / n == i % n) ? 1.0 : 0.0;
}
/* D (n x n) = the inverse of the lower triangle L (leading dimension q; both by columns): the diagonal blocks of INVB columns by
   one batched solve, then pairs of inverted blocks are joined, X21 = -X22 L21 X11, until one block is left.  Three times as fast as
   one triangular solve with the unit matrix, but less accurate for a badly conditioned L: good enough here, where a solve is only
   a correction. */
#define INVB 128
static void invert_lower(ml_t* h, int n, const double* L, int q, double* D) {
    const double *one = h->dc, *zero = h->dc + 1, *mone = h->dc + 2;
    const int nf = n / INVB, rest = n % INVB;
    k_eye<<<(unsigned)(((long long)n * n + TPB - 1) / TPB), TPB>>>(n, D);
    if (nf) {
        double** p = (double**)malloc(2 * nf * sizeof(double*));
        for (int k = 0; k < nf; ++k) { p[k] = (double*)L + (size_t)k * INVB * (q + 1); p[nf + k] = D + (size_t)k * INVB * (n + 1); }
        CK(cudaMemcpy(h->iptr, p, 2 * nf * sizeof(double*), cudaMemcpyHostToDevice));
        free(p);
        CK(cublasDtrsmBatched(h->bl, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, INVB, INVB, one, h->iptr, q, h->iptr + nf, n, nf));
    }
    if (rest) CK(cublasDtrsm(h->bl, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, rest, rest, one,
                             L + (size_t)nf * INVB * (q + 1), q, D + (size_t)nf * INVB * (n + 1), n));
    for (int s = INVB; s < n; s *= 2) for (int j = 0; j + s < n; j += 2 * s) {
        const int m = n - j - s < s ? n - j - s : s;
        CK(cublasDgemm(h->bl, CUBLAS_OP_N, CUBLAS_OP_N, m, s, s, one, L + (size_t)j * q + j + s, q, D + (size_t)j * (n + 1), n, zero, h->iwork, m));
        CK(cublasDgemm(h->bl, CUBLAS_OP_N, CUBLAS_OP_N, m, s, m, mone, D + (size_t)(j + s) * (n + 1), n, h->iwork, m, zero, D + (size_t)j * n + j + s, n));
    }
}
int ml_factor(void* hv, double* G, int blk, int single) {
    ml_t* h = (ml_t*)hv;
    int q = h->q;
    if (q <= single) blk = q;
    if (!h->so) CK(cusolverDnCreate(&h->so));
    if (!h->finfo) CK(cudaMalloc(&h->finfo, sizeof(int)));
    if (!h->fwork) {
        CK(cusolverDnDpotrf_bufferSize(h->so, CUBLAS_FILL_MODE_LOWER, q, G, q, &h->flwork));
        h->fwork = dalloc(h->flwork > 0 ? h->flwork : 1);
        int nb = (q + blk - 1) / blk;
        CK(cudaMalloc(&h->dinv, (size_t)nb * blk * blk * sizeof(double)));
        h->iwork = dalloc((size_t)blk * blk / 4 + INVB * (size_t)blk); CK(cudaMalloc(&h->iptr, 2 * (blk / INVB + 1) * sizeof(double*)));
    }
    CK(cusolverDnDpotrf(h->so, CUBLAS_FILL_MODE_LOWER, q, G, q, h->fwork, h->flwork, h->finfo));
    h->nblk = 0; h->fG = G;
    for (int j0 = 0; j0 < q; j0 += blk) {
        int j1 = j0 + blk < q ? j0 + blk : q, n = j1 - j0;
        double* D = h->dinv + (size_t)h->nblk * blk * blk;
        invert_lower(h, n, G + (size_t)j0 * q + j0, q, D);
        blk_t* b = &h->blk[h->nblk++];
        b->j0 = j0; b->j1 = j1; b->D = D;
    }
    int info;
    CK(cudaMemcpy(&info, h->finfo, sizeof(info), cudaMemcpyDeviceToHost));
    return info;
}

/* Solves with the factor rounded to single precision.  A step is u - M^-1 g with the gradient g in double precision, so M
   only has to be a fixed positive definite matrix close to S: the fixed point does not move, since the error of a solve
   is relative to g, which goes to zero. */
__global__ void k_d2s(long long n, const double* a, float* b) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < n) b[i] = (float)a[i];
}
__global__ void k_s2d(long long n, const float* a, double* b) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < n) b[i] = (double)a[i];
}
static void need32(ml_t* h) {                /* the work vectors and constants of the single precision solves */
    if (h->fc) return;
    CK(cudaMalloc(&h->y32, (size_t)h->q * sizeof(float))); CK(cudaMalloc(&h->t32, (size_t)h->q * sizeof(float)));
    CK(cudaMalloc(&h->fc, 4 * sizeof(float)));
    float c[4] = {1.0f, 0.0f, -1.0f, 0.0f};
    CK(cudaMemcpy(h->fc, c, sizeof(c), cudaMemcpyHostToDevice));
}
/* The factor of ml_factor rounded to single precision for the solves.  The factorization stays in double precision:
   a single precision factorization of the metric changes the iteration counts on some instances, the rounding of
   the finished factor does not, and a solve then reads half the memory (the factor is the largest stream of an
   iteration on the large instances). */
void ml_round32(void* hv) {
    ml_t* h = (ml_t*)hv;
    int q = h->q;
    if (!h->nblk) return;
    int blk = h->blk[0].j1 - h->blk[0].j0;
    need32(h);
    if (!h->rdinv32) {
        if (h->nblk > 1) CK(cudaMalloc(&h->r32, (size_t)q * q * sizeof(float)));
        CK(cudaMalloc(&h->rdinv32, (size_t)h->nblk * blk * blk * sizeof(float)));
    }
    if (h->nblk > 1) k_d2s<<<(unsigned)(((long long)q * q + TPB - 1) / TPB), TPB>>>((long long)q * q, h->fG, h->r32);
    for (int k = 0; k < h->nblk; ++k) {
        int j0 = h->blk[k].j0, j1 = h->blk[k].j1, n = j1 - j0;
        float* D = h->rdinv32 + (size_t)k * blk * blk;
        k_d2s<<<(unsigned)(((long long)n * n + TPB - 1) / TPB), TPB>>>((long long)n * n, h->blk[k].D, D);
        h->blk32[k].j0 = j0; h->blk32[k].j1 = j1; h->blk32[k].D = D;
        h->blk32[k].B = j1 < q ? h->r32 + (size_t)j0 * q + j1 : NULL;
    }
    h->nblk32 = h->nblk;
}
static void solve(ml_t* h) {                /* t1 = S^-1 rhs */
    const float *one = h->fc, *zero = h->fc + 1, *mone = h->fc + 2;
    int q = h->q;
    float *y = h->y32, *t = h->t32;
    k_d2s<<<(unsigned)((q + TPB - 1) / TPB), TPB>>>(q, h->rhs, y);
    for (int k = 0; k < h->nblk32; ++k) {
        int j0 = h->blk32[k].j0, j1 = h->blk32[k].j1, n = j1 - j0;
        CK(cublasSgemv(h->bl, CUBLAS_OP_N, n, n, one, h->blk32[k].D, n, y + j0, 1, zero, t, 1));
        CK(cublasScopy(h->bl, n, t, 1, y + j0, 1));
        if (h->blk32[k].B) CK(cublasSgemv(h->bl, CUBLAS_OP_N, q - j1, n, mone, h->blk32[k].B, q, t, 1, one, y + j1, 1));
    }
    for (int k = h->nblk32 - 1; k >= 0; --k) {
        int j0 = h->blk32[k].j0, j1 = h->blk32[k].j1, n = j1 - j0;
        if (h->blk32[k].B) CK(cublasSgemv(h->bl, CUBLAS_OP_T, q - j1, n, mone, h->blk32[k].B, q, y + j1, 1, one, y + j0, 1));
        CK(cublasSgemv(h->bl, CUBLAS_OP_T, n, n, one, h->blk32[k].D, n, y + j0, 1, zero, t, 1));
        CK(cublasScopy(h->bl, n, t, 1, y + j0, 1));
    }
    k_s2d<<<(unsigned)((q + TPB - 1) / TPB), TPB>>>(q, y, h->t1);
}

/* x = S^-1 b with the factorization of ml_factor and ml_round32, as in a step (for the tests) */
void ml_solve(void* hv, const double* b, double* x) {
    ml_t* h = (ml_t*)hv;
    CK(cublasDcopy(h->bl, h->q, b, 1, h->rhs, 1));
    solve(h);
    CK(cublasDcopy(h->bl, h->q, h->t1, 1, x, 1));
}

/* the rows of the groups: z, yt for the argument w of the prox in the metric (sdr, sig), the budgets with the shifts vsh */
#define LARGE 32                                               /* blocks of BE rows from which a second device-wide pass pays */
static void groups(ml_t* h, const double* vsh, double* lam, int* lnit, double* th, int* tnit, const double* w, const double* sdr, const double* sig, double* z, double* yt) {
    if (h->bud_ng) for (int pass = h->bud_nb > LARGE * h->bud_ng ? 0 : 1; pass < 2; ++pass) {
        budget_eval<<<h->bud_nb, BE>>>(h->bud_bk0, h->bud_bk1, h->bud_bg, h->bud_idx, h->bud_vol, vsh, h->bud_t, h->bud_cap, lam, w, sdr, z, yt, h->gsc, h->bud_part);
        if (!pass) budget_newton<<<GRID(h->bud_ng), TPB>>>(h->bud_ng, h->bud_L, lam, h->bud_gp, h->bud_part);
        else budget_dual<<<h->bud_ng, BD>>>(h->bud_ptr, h->bud_idx, h->bud_vol, vsh, h->bud_t, h->bud_cap, h->bud_L, lam, w, sdr, z, yt, lnit, 80, h->gsc, h->bud_gp, h->bud_part);
    }
    if (h->mx_ng) for (int pass = h->mx_nb > LARGE * h->mx_ng ? 0 : 1; pass < 2; ++pass) {
        maxg_eval<<<h->mx_nb, BE>>>(h->mx_bk0, h->mx_bk1, h->mx_bg, h->mx_idx, h->mx_sg, h->mx_b, th, w, sdr, sig, z, yt, h->gsc, h->gsc2, h->mx_part);
        if (!pass) maxg_newton<<<GRID(h->mx_ng), TPB>>>(h->mx_ng, h->mx_c, th, h->mx_gp, h->mx_part);
        else maxg_dual<<<h->mx_ng, BD>>>(h->mx_ptr, h->mx_idx, h->mx_sg, h->mx_b, h->mx_c, th, w, sdr, sig, z, yt, tnit, 60, h->gsc, h->gsc2, h->mx_gp, h->mx_part);
    }
}

/* ut = u - S^-1 (H u + c + K~'y),  vt = K~ ut,  (w, z, yt) = the dual half */
void ml_step(void* hv) {
    ml_t* h = (ml_t*)hv;
    int q = h->q, m = h->m;
    spmv(h, 2, h->u, h->hu);
    spmv(h, 1, h->y, h->kty);
    if (h->rank1) CK(cublasDdot(h->bl, m, h->akg, 1, h->y, 1, h->dc + 3));
    k_rhs<<<GRID(q), TPB>>>(q, h->hu, h->cg, h->kty, h->rank1 ? h->mug : NULL, h->dc + 3, h->rhs);
    solve(h);
    k_sub<<<GRID(q), TPB>>>(q, h->u, h->t1, h->ut);
    spmv(h, 0, h->ut, h->vt);
    if (h->rank1) {
        CK(cublasDdot(h->bl, q, h->mug, 1, h->ut, 1, h->dc + 4));
        k_axpy1<<<GRID(m), TPB>>>(m, h->akg, h->dc + 4, h->vt);
    }
    for (int k = 0; k < h->nset; ++k) {
        const set_t* s = &h->set[k];
        long long o = s->o;
        pwq_dual<<<GRID(s->n), TPB>>>(s->n, s->K, h->y + o, h->vt + o, h->v + o, h->s + o, h->sdr + o, h->sig + o, s->B, s->G, s->S, s->lo, s->hi,
                                     h->w + o, h->z + o, h->yt + o);
    }
    groups(h, h->bud_vsh, h->bud_lam, h->bud_nit, h->mx_th, h->mx_nit, h->w, h->sdr, h->sig, h->z, h->yt);
    CK(cudaGetLastError());
}

/* the data of the check: the unscaled H (CSR, q x q), the scalings, the unscaled c, the quadratic coefficient of every
   row, constant arrays of zeros and ones over the rows, the hinge terms of all rows, and multipliers of its own for
   the groups (the iteration keeps its starting points) */
void ml_kkt_setup(void* hv, long long nnz, void* indptr, void* indices, void* data, const double* dc, const double* dr, const double* c0,
                  const double* quad, const double* zeros, const double* ones, long long nhinge, const long long* hrow, const double* hsgn,
                  const double* ht, const double* ha, const double* hb, double* k_lam, double* k_th, int* k_nit) {
    ml_t* h = (ml_t*)hv;
    int q = h->q, m = h->m;
    h->h0 = NULL;
    if (nnz) {
        CK(cusparseCreateCsr(&h->h0, q, q, nnz, indptr, indices, data, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
        CK(cusparseCreateDnVec(&h->h0x, q, h->dc, CUDA_R_64F)); CK(cusparseCreateDnVec(&h->h0y, q, h->dc, CUDA_R_64F));
        fit_spbuf(h);                                  /* one work buffer large enough for all the matrices */
    }
    h->dc_ = dc; h->dr = dr; h->c0 = c0; h->quad = quad; h->zeros = zeros; h->ones = ones;
    h->nhinge = nhinge; h->hrow = hrow; h->hsgn = hsgn; h->ht = ht; h->ha = ha; h->hb = hb;
    h->k_lam = k_lam; h->k_th = k_th; h->k_nit = k_nit;
    h->arg = dalloc(m); h->wk = dalloc(m); h->zk = dalloc(m); h->yh = dalloc(m); h->ys = dalloc(m);
    h->uo = dalloc(q); h->hu0 = dalloc(q); h->ktr = dalloc(q);
    h->nbq = GRID(q); h->nbm = GRID(m); h->nbh = (int)((nhinge + TPB - 1) / TPB);
    h->npart = (size_t)5 * h->nbq + (size_t)4 * h->nbm + h->nbh + h->mx_ng;
    h->part = dalloc(h->npart);
    h->hpart = (double*)malloc((h->npart ? h->npart : 1) * sizeof(double));
}

/* out: max |g|, max |K'yh|, max |H u|, max |r - z|, max |r|, u'H u, c'u, yh'z, f(z)  at the last step (ut, yt, vt) */
void ml_kkt(void* hv, double* out) {
    ml_t* h = (ml_t*)hv;
    int q = h->q, m = h->m;
    double *pq = h->part, *pm = pq + (size_t)5 * h->nbq, *ph = pm + (size_t)4 * h->nbm, *pg = ph + h->nbh;
    k_scale<<<GRID(q), TPB>>>(q, h->ut, h->dc_, h->uo);
    if (h->h0) {
        double one = 1.0, zero = 0.0;
        CK(cusparseDnVecSetValues(h->h0x, h->uo)); CK(cusparseDnVecSetValues(h->h0y, h->hu0));
        CK(cusparseSpMV(h->sp, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, h->h0, h->h0x, &zero, h->h0y, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, h->spbuf));
    } else CK(cudaMemsetAsync(h->hu0, 0, (size_t)q * 8, 0));
    k_kkt_arg<<<GRID(m), TPB>>>(m, h->vt, h->yt, h->dr, h->arg);
    for (int k = 0; k < h->nset; ++k) {                   /* z = prox of f at arg with unit weights, yh = arg - z */
        const set_t* s = &h->set[k];
        long long o = s->o;
        pwq_dual<<<GRID(s->n), TPB>>>(s->n, s->K, h->arg + o, h->zeros + o, h->zeros + o, h->zeros + o, h->ones + o, h->ones + o, s->B, s->G, s->S,
                                     s->lo, s->hi, h->wk + o, h->zk + o, h->yh + o);
    }
    groups(h, h->bud_vol, h->k_lam, h->k_nit, h->k_th, h->k_nit, h->wk, h->ones, h->ones, h->zk, h->yh);
    k_div<<<GRID(m), TPB>>>(m, h->yh, h->dr, h->ys);
    spmv(h, 1, h->ys, h->ktr);
    if (h->rank1) CK(cublasDdot(h->bl, m, h->akg, 1, h->ys, 1, h->dc + 5));
    k_kkt_q<<<h->nbq, TPB>>>(q, h->uo, h->hu0, h->c0, h->ktr, h->rank1 ? h->mug : NULL, h->dc + 5, h->dc_, pq, h->nbq);
    k_kkt_m<<<h->nbm, TPB>>>(m, h->vt, h->dr, h->zk, h->yh, h->quad, pm, h->nbm);
    if (h->nbh) k_kkt_h<<<h->nbh, TPB>>>(h->nhinge, h->hrow, h->hsgn, h->ht, h->ha, h->hb, h->zk, ph);
    if (h->mx_ng) k_kkt_mx<<<h->mx_ng, TPB>>>(h->mx_ptr, h->mx_idx, h->mx_sg, h->mx_b, h->mx_c, h->zk, pg);
    CK(cudaMemcpy(h->hpart, h->part, h->npart * sizeof(double), cudaMemcpyDeviceToHost));
    const double* p = h->hpart;
    for (int k = 0; k < 9; ++k) out[k] = 0.0;
    for (int b = 0; b < h->nbq; ++b) {
        out[0] = fmax(out[0], p[b]); out[1] = fmax(out[1], p[h->nbq + b]); out[2] = fmax(out[2], p[2 * h->nbq + b]);
        out[5] += p[3 * h->nbq + b]; out[6] += p[4 * h->nbq + b];
    }
    p += (size_t)5 * h->nbq;
    for (int b = 0; b < h->nbm; ++b) {
        out[3] = fmax(out[3], p[b]); out[4] = fmax(out[4], p[h->nbm + b]); out[7] += p[2 * h->nbm + b]; out[8] += p[3 * h->nbm + b];
    }
    p += (size_t)4 * h->nbm;
    for (int b = 0; b < h->nbh + h->mx_ng; ++b) out[8] += p[b];
}

/* which product a matrix uses: 0 the library routine, 1 the warp-per-row kernel */
void ml_spmv_mode(void* hv, int which, int custom) { ((ml_t*)hv)->custom[which] = custom; }

/* seconds per product of matrix `which` with the library routine (out[0]), the warp-per-row kernel (out[1]) and the
   block-per-row kernel (out[2]), n products each with one wait at the end, and the largest difference to the library
   result relative to its largest entry (out[3]) */
void ml_spmv_bench(void* hv, int which, int n, double* out) {
    ml_t* h = (ml_t*)hv;
    int rows = h->mrows[which], cols = h->mcols[which], keep = h->custom[which];
    double *x = dalloc(cols), *y0 = dalloc(rows), *y1 = dalloc(rows), *y2 = dalloc(rows);
    double* hx = (double*)malloc(sizeof(double) * cols);
    for (int i = 0; i < cols; ++i) hx[i] = 0.5 + (double)((i * 7919) % 1000) / 1000.0;
    CK(cudaMemcpy(x, hx, sizeof(double) * cols, cudaMemcpyHostToDevice));
    for (int c = 0; c < 3; ++c) {
        h->custom[which] = c;
        double* y = c == 0 ? y0 : (c == 1 ? y1 : y2);
        for (int j = 0; j < 3; ++j) spmv1(h, which, x, y, 0);
        CK(cudaDeviceSynchronize());
        double t = now_s();
        for (int j = 0; j < n; ++j) spmv1(h, which, x, y, 0);
        CK(cudaDeviceSynchronize());
        out[c] = (now_s() - t) / n;
    }
    h->custom[which] = keep;
    double *a = (double*)malloc(sizeof(double) * rows), *b = (double*)malloc(sizeof(double) * rows), *c2 = (double*)malloc(sizeof(double) * rows);
    CK(cudaMemcpy(a, y0, sizeof(double) * rows, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b, y1, sizeof(double) * rows, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(c2, y2, sizeof(double) * rows, cudaMemcpyDeviceToHost));
    double d = 0.0, mx = 0.0;
    for (int i = 0; i < rows; ++i) { d = fmax(d, fmax(fabs(a[i] - b[i]), fabs(a[i] - c2[i]))); mx = fmax(mx, fabs(a[i])); }
    out[3] = mx > 0.0 ? d / mx : d;
    free(a); free(b); free(c2); free(hx); cudaFree(x); cudaFree(y0); cudaFree(y1); cudaFree(y2);
}


/* seconds per product with K (out[0] assembled, out[1] factored) and with K' (out[2], out[3]), and the largest
   difference of the two forms relative to the largest entry (out[4] for K, out[5] for K') */
void ml_fact_bench(void* hv, int n, double* out) {
    ml_t* h = (ml_t*)hv;
    int keep = h->fact, q = h->q, m = h->m;
    double *x = dalloc(q), *y = dalloc(m), *ya[2] = {dalloc(m), dalloc(m)}, *xa[2] = {dalloc(q), dalloc(q)};
    double *hx = (double*)malloc(sizeof(double) * q), *hy = (double*)malloc(sizeof(double) * m);
    for (int i = 0; i < q; ++i) hx[i] = 0.5 + (double)((i * 7919) % 1000) / 1000.0;
    for (int i = 0; i < m; ++i) hy[i] = 0.5 + (double)((i * 104729LL) % 1000) / 1000.0;
    CK(cudaMemcpy(x, hx, sizeof(double) * q, cudaMemcpyHostToDevice)); CK(cudaMemcpy(y, hy, sizeof(double) * m, cudaMemcpyHostToDevice));
    for (int c = 0; c < 2; ++c) for (int w = 0; w < 2; ++w) {
        h->fact = c ? 3 : 0;
        for (int j = 0; j < 3; ++j) { if (w == 0) spmv(h, 0, x, ya[c]); else spmv(h, 1, y, xa[c]); }
        CK(cudaDeviceSynchronize());
        double t = now_s();
        for (int j = 0; j < n; ++j) { if (w == 0) spmv(h, 0, x, ya[c]); else spmv(h, 1, y, xa[c]); }
        CK(cudaDeviceSynchronize());
        out[2 * w + c] = (now_s() - t) / n;
    }
    h->fact = keep;
    for (int w = 0; w < 2; ++w) {
        int len = w == 0 ? m : q;
        double *a = (double*)malloc(sizeof(double) * len), *b = (double*)malloc(sizeof(double) * len);
        CK(cudaMemcpy(a, w == 0 ? ya[0] : xa[0], sizeof(double) * len, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b, w == 0 ? ya[1] : xa[1], sizeof(double) * len, cudaMemcpyDeviceToHost));
        double d = 0.0, mx = 0.0;
        for (int i = 0; i < len; ++i) { d = fmax(d, fabs(a[i] - b[i])); mx = fmax(mx, fabs(a[i])); }
        out[4 + w] = mx > 0.0 ? d / mx : d;
        free(a); free(b);
    }
    free(hx); free(hy); cudaFree(x); cudaFree(y); cudaFree(ya[0]); cudaFree(ya[1]); cudaFree(xa[0]); cudaFree(xa[1]);
}

/* the product of matrix `which` by the fastest of the three ways, measured (n products each); returns the way */
void ml_spmv_bench(void* hv, int which, int n, double* out);
void ml_fact_bench(void* hv, int n, double* out);
int ml_spmv_tune(void* hv, int which, int n) {
    ml_t* h = (ml_t*)hv;
    if (!h->mat[which]) return 0;
    double out[4];
    ml_spmv_bench(hv, which, n, out);
    int best = 0;
    for (int c = 1; c < 3; ++c) if (out[c] < out[best]) best = c;
    h->custom[which] = best;
    return best;
}
void ml_fact_use(void* hv, int bits) { ((ml_t*)hv)->fact = bits; }
/* the factored form for K and for K' only where it is faster than the assembled matrix, measured; returns the bits */
int ml_fact_tune(void* hv, int n) {
    ml_t* h = (ml_t*)hv;
    double out[6];
    ml_fact_bench(hv, n, out);
    h->fact = (out[1] < out[0] ? 1 : 0) | (out[3] < out[2] ? 2 : 0);
    return h->fact;
}

/* gam = A^-1 b by elimination with row pivoting; 0 if a pivot vanishes or the result is not finite */
static int small_solve(int n, double* A, double* b) {
    for (int k = 0; k < n; ++k) {
        int p = k; double best = fabs(A[k * n + k]);
        for (int i = k + 1; i < n; ++i) if (fabs(A[i * n + k]) > best) { best = fabs(A[i * n + k]); p = i; }
        if (!(best > 0.0)) return 0;
        if (p != k) {
            for (int j = 0; j < n; ++j) { double t = A[k * n + j]; A[k * n + j] = A[p * n + j]; A[p * n + j] = t; }
            double t = b[k]; b[k] = b[p]; b[p] = t;
        }
        for (int i = k + 1; i < n; ++i) {
            double l = A[i * n + k] / A[k * n + k];
            if (l != 0.0) { for (int j = k + 1; j < n; ++j) A[i * n + j] -= l * A[k * n + j]; b[i] -= l * b[k]; }
        }
    }
    for (int k = n - 1; k >= 0; --k) {
        double t = b[k];
        for (int j = k + 1; j < n; ++j) t -= A[k * n + j] * b[j];
        b[k] = t / A[k * n + k];
    }
    for (int k = 0; k < n; ++k) if (!isfinite(b[k])) return 0;
    return 1;
}

/* the next point: F(z) = z + rho (T z - z), accelerated by the history (type II, P seminorm), with the safeguard */
void ml_anderson(void* hv) {
    ml_t* h = (ml_t*)hv;
    int q = h->q, m = h->m, aa = h->aa, w = aa + 2;
    int nw = 1 - h->cur;                                   /* the set the new F(z) is written to */
    double **Fn = h->F[nw], **Fo = h->F[h->cur];
    h->c = 1 - h->c;
    double* rcol = h->R + (size_t)m * (aa + h->c);
    double* rprev = h->R + (size_t)m * (aa + 1 - h->c);
    int nh = 0; double rn = INFINITY;
    double Am[AAMAX * AAMAX]; gam_t gam;
    if (h->hist) {
        int j = h->n % aa;
        k_aa_qd<<<GRID(q), TPB>>>(q, h->u, h->ut, h->rho, Fo[0], Fn[0], h->B0 + (size_t)q * j);
        k_aa_md<<<GRID(m), TPB>>>(m, h->y, h->yt, h->v, h->vt, h->sq, h->rho, rprev, Fo[1], Fo[2], Fn[1], Fn[2], rcol,
                                  h->R + (size_t)m * j, h->B1 + (size_t)m * j, h->B2 + (size_t)m * j);
        nh = h->n + 1 < aa ? h->n + 1 : aa;
        CK(cublasDgemm(h->bl, CUBLAS_OP_T, CUBLAS_OP_N, w, w, m, h->dc, h->R, m, h->R, m, h->dc + 1, h->Gd, w));
        CK(cudaMemcpy(h->Gh, h->Gd, (size_t)w * w * 8, cudaMemcpyDeviceToHost));
        int cr = aa + h->c;
        for (int a = 0; a < nh; ++a) { for (int b = 0; b < nh; ++b) Am[a * nh + b] = h->Gh[a * w + b]; gam.g[a] = h->Gh[a * w + cr]; }
        rn = sqrt(h->Gh[cr * w + cr]);
    } else {
        k_aa_q<<<GRID(q), TPB>>>(q, h->u, h->ut, h->rho, Fn[0]);
        k_aa_m<<<GRID(m), TPB>>>(m, h->y, h->yt, h->v, h->vt, h->sq, h->rho, Fn[1], Fn[2], rcol);
    }
    if (h->has_fb && rn > h->aa_safe * h->rn_prev) {       /* the accelerated point was worse: the plain step from the one before */
        h->u = h->fb[0]; h->y = h->fb[1]; h->v = h->fb[2];
        h->hist = 0; h->n = 0; h->has_fb = 0; h->rej++;
        return;
    }
    if (h->hist) h->n++;
    h->hist = 1; h->cur = nw; h->rn_prev = rn; h->has_fb = 0;
    h->u = Fn[0]; h->y = Fn[1]; h->v = Fn[2];
    if (nh) {
        double tr = 0.0;
        for (int a = 0; a < nh; ++a) tr += Am[a * nh + a];
        for (int a = 0; a < nh; ++a) Am[a * nh + a] += 1e-10 * tr / nh;
        if (small_solve(nh, Am, gam.g)) {
            k_aa_c1<<<GRID(q), TPB>>>(q, Fn[0], h->B0, gam, nh, h->A[0]);
            k_aa_c2<<<GRID(m), TPB>>>(m, Fn[1], Fn[2], h->B1, h->B2, gam, nh, h->A[1], h->A[2]);
            h->u = h->A[0]; h->y = h->A[1]; h->v = h->A[2];
            h->fb[0] = Fn[0]; h->fb[1] = Fn[1]; h->fb[2] = Fn[2]; h->has_fb = 1; h->acc++;
        }
    }
}

void ml_counts(void* hv, long long* acc, long long* rej) { ml_t* h = (ml_t*)hv; *acc = h->acc; *rej = h->rej; }

void ml_destroy(void* hv) {
    ml_t* h = (ml_t*)hv;
    cudaDeviceSynchronize();
    for (int s = 0; s < 2; ++s) for (int k = 0; k < 3; ++k) cudaFree(h->F[s][k]);
    for (int k = 0; k < 3; ++k) { cudaFree(h->P[k]); cudaFree(h->A[k]); }
    cudaFree(h->R); cudaFree(h->B0); cudaFree(h->B1); cudaFree(h->B2); cudaFree(h->Gd);
    cudaFree(h->hu); cudaFree(h->kty); cudaFree(h->rhs); cudaFree(h->t1); cudaFree(h->dc); cudaFree(h->spbuf);
    cudaFree(h->gsc); cudaFree(h->gsc2); cudaFree(h->fd); cudaFree(h->ft);
    cudaFree(h->finfo); cudaFree(h->fwork); cudaFree(h->dinv); cudaFree(h->iwork); cudaFree(h->iptr); cudaFree(h->r32); cudaFree(h->rdinv32); cudaFree(h->y32); cudaFree(h->t32); cudaFree(h->fc);
    if (h->so) cusolverDnDestroy(h->so);
    cudaFree(h->arg); cudaFree(h->wk); cudaFree(h->zk); cudaFree(h->yh); cudaFree(h->ys); cudaFree(h->uo); cudaFree(h->hu0); cudaFree(h->ktr); cudaFree(h->part);
    free(h->hpart);
    if (h->h0) { cusparseDestroySpMat(h->h0); cusparseDestroyDnVec(h->h0x); cusparseDestroyDnVec(h->h0y); }
    for (int k = 0; k < NMAT; ++k) if (h->mat[k]) { cusparseDestroySpMat(h->mat[k]); cusparseDestroyDnVec(h->vx[k]); cusparseDestroyDnVec(h->vy[k]); }
    cusparseDestroy(h->sp); cublasDestroy(h->bl);
    free(h);
}

}
