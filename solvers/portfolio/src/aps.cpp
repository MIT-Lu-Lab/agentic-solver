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

// Structured primal-dual interior-point method. Notation follows docs/algorithm.md.
//
// Split w = a - b and w_t - w_{t-1} = p - q with a,b,p,q >= 0. After eliminating
// everything local, each stock has a tridiagonal Newton block, and stocks interact
// only through K = nf + 2 multipliers per period (net, factors, gross).
#include "aps.h"
#include "dual.h"
#include "pool.h"
#include "simd.h"

#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <optional>
#include <new>
#include <vector>

namespace {

constexpr int CH = 64;       // stocks per chunk (cache block, SIMD length)
constexpr int MAX_GROUPS = 32;  // reduction granularity; fixed so results do not depend on threads

// Uninitialized aligned memory; the thread that will use a part zeroes it first (NUMA first touch).
struct Mem {
    double *p = nullptr;
    Mem() = default;
    Mem(const Mem &) = delete;
    ~Mem() { std::free(p); }
    void alloc(size_t n) {
        constexpr size_t huge = size_t(1) << 21;
        const size_t bytes = n * sizeof(double), al = bytes >= huge ? huge : 64;
        std::free(p);
        p = static_cast<double *>(std::aligned_alloc(al, (bytes + al) / al * al));
        if (!p) throw std::bad_alloc();
        if (al == huge) madvise(p, bytes, MADV_HUGEPAGE);
    }
};

struct Buf {  // view into Mem
    double *p = nullptr;
    double &operator[](size_t i) { return p[i]; }
    double operator[](size_t i) const { return p[i]; }
};

// In-place Cholesky of the lower triangle of a column-major k x k matrix.
bool cholesky(double *A, int k) {
    double dmax = 0;
    for (int j = 0; j < k; ++j) dmax = std::max(dmax, A[j + j * k]);
    for (int j = 0; j < k; ++j) {
        double *cj = A + j * k;
        double d = cj[j];
        if (!(d > 1e-30 * dmax)) return false;
        d = std::sqrt(d);
        double inv = 1.0 / d;
        cj[j] = d;
        SIMD for (int i = j + 1; i < k; ++i) cj[i] *= inv;
        for (int l = j + 1; l < k; ++l) {
            double *cl = A + l * k;
            double f = cj[l];
            SIMD for (int i = l; i < k; ++i) cl[i] -= f * cj[i];
        }
    }
    return true;
}

void chol_solve(const double *L, int k, double *x) {
    for (int j = 0; j < k; ++j) {
        const double *cj = L + j * k;
        double v = x[j] /= cj[j];
        SIMD for (int i = j + 1; i < k; ++i) x[i] -= v * cj[i];
    }
    for (int j = k - 1; j >= 0; --j) {
        const double *cj = L + j * k;
        double v = x[j];
        SIMD_R(reduction(- : v)) for (int i = j + 1; i < k; ++i) v -= cj[i] * x[i];
        x[j] = v / cj[j];
    }
}

typedef double vec __attribute__((vector_size(32)));
constexpr int VL = 4;

// out[r] += h . Y[:, r] for nc columns of stride CH. Entries past the chunk length are zero.
template <int R>
inline void dot_block(const double *h, const double *Y, double *out) {
    vec s[R] = {};
    for (int j = 0; j < CH; j += VL) {
        vec hv = *reinterpret_cast<const vec *>(h + j);
        for (int r = 0; r < R; ++r) s[r] += hv * *reinterpret_cast<const vec *>(Y + r * CH + j);
    }
    for (int r = 0; r < R; ++r) out[r] += (s[r][0] + s[r][1]) + (s[r][2] + s[r][3]);
}
inline void dots(const double *h, const double *Y, int nc, double *out) {
    int r = 0;
    for (; r + 7 <= nc; r += 7) dot_block<7>(h, Y + r * CH, out + r);
    for (; r < nc; ++r) dot_block<1>(h, Y + r * CH, out + r);
}

struct Solver {
    const aps_problem &P;
    const aps_options &O;
    int n, T, N, KB, K, NB, nc, ng, npair, npt, dim, nthreads;
    // N free periods, T trades, KB = 1+nf exposure rows, K = KB+1 coupling rows per period
    double bm1, gross, scale_w;
    bool half;  // b == 1.5

    // All arrays of a chunk are contiguous: chunk c starts at c * stride in every view below.
    Mem mem;
    size_t stride = 0;
    // per stock: slot j at sat(c) + j; exposures B and their pairwise products BB: columns of length CH
    Buf al, d2, w0, wT, B, BB;
    // per trade / per free period: slot j at at(c, t) + j
    Buf spr, cb;
    Buf a, b, za, zb, p, q, zp, zq, pi;
    Buf ia, ib, ip, iq, fa, fb, iS, sig, G, fp, fq, iHS, id, l, v, rp0, rq0, Rpi, u;
    Buf da, db, dza, dzb, dp, dq, dzp, dzq, dpi;
    // per period: [t*KB+k]
    std::vector<double> lb, ub, sl, su, yl, yu, r, dr, dsl, dyl, dyu, Sig2, Minv, rhor, cl, cu;
    std::vector<char> fixed;
    std::vector<double> y, dy;          // [t*K+k]; slot KB holds theta
    std::vector<double> gs, dg, cg;     // gross slack
    std::vector<double> Ry, Rth;
    std::vector<double> S, rhs;
    double count = 0, mu = 0;

    Solver(const aps_problem &P_, const aps_options &O_) : P(P_), O(O_) {}

    size_t sat(int c) const { return size_t(c) * stride; }
    size_t at(int c, int t) const { return size_t(c) * stride + size_t(t) * CH; }
    int len(int c) const { return std::min(CH, n - c * CH); }
    int gbeg(int g) const { return int((long(nc) * g) / ng); }
    double pw(double x) const { return half ? std::sqrt(x) : std::pow(x, bm1); }

    // Run f(chunk, group accumulator) over all chunks and sum the accumulators in group order.
    template <class F>
    void sweep(std::vector<double> &acc, int na, F &&f) {
        const size_t gs_ = (size_t(na) + 23) / 8 * 8;  // whole cache lines plus one, against false sharing
        if (acc_cap < gs_ * ng) { acc_mem.alloc(gs_ * ng); acc_cap = gs_ * ng; }
        double *bp = acc_mem.p;
        acc.resize(na);
        double *d = acc.data();
        constexpr int SL = 256;
        const int nsl = (na + SL - 1) / SL;
        pool->run(ng, [&](int g) {
            std::memset(bp + g * gs_, 0, gs_ * sizeof(double));
            for (int c = gbeg(g); c < gbeg(g + 1); ++c) f(c, bp + g * gs_);
        });
        auto slice = [&](int k) { reduce(bp, gs_, d, k * SL, std::min(na, (k + 1) * SL)); };
        if (nsl <= Pool::MAX_JOBS) pool->run(nsl, slice);
        else for (int k = 0; k < nsl; ++k) slice(k);
    }
    void reduce(const double *bp, size_t gs_, double *d, int lo, int hi) const {
        for (int i = lo; i < hi; ++i) d[i] = bp[i];
        for (int g = 1; g < ng; ++g) {
            const double *s = bp + g * gs_;
            SIMD for (int i = lo; i < hi; ++i) d[i] += s[i];
        }
    }
    // Run f(chunk) over all chunks.
    template <class F>
    void each_chunk(F &&f) {
        pool->run(ng, [&](int g) { for (int c = gbeg(g); c < gbeg(g + 1); ++c) f(c); });
    }
    Mem acc_mem;
    size_t acc_cap = 0;
    Pool *pool = nullptr;
    std::optional<Pool::Session> session;

    // Same for a max-reduction in slot 0 and sums in the others.
    template <class F>
    void sweep_max(std::vector<double> &acc, int na, F &&f) {
        double *bp;
        std::vector<double> buf(size_t(ng) * 16, 0.0);
        bp = buf.data();
        pool->run(ng, [&](int g) {
            for (int c = gbeg(g); c < gbeg(g + 1); ++c) f(c, bp + size_t(g) * 16);
        });
        acc.assign(na, 0.0);
        for (int g = 0; g < ng; ++g) {
            acc[0] = std::max(acc[0], bp[size_t(g) * 16]);
            acc[1] = std::max(acc[1], bp[size_t(g) * 16 + 1]);
            for (int i = 2; i < na; ++i) acc[i] += bp[size_t(g) * 16 + i];
        }
    }

    bool setup();
    void start();
    void factor(std::vector<double> &acc);
    bool schur(const std::vector<double> &acc);
    void solve_rhs(int c, double smu, bool corr, double *Cu, double *s2);
    void solve_tri(int c, const double *f, double *x) const;
    void small_solve(const double *Cu, const double *s2, double smu, bool corr);
    void direction(double smu, bool corr, double &rp, double &rd, double &cross);
    void step(double ap, double ad);
    void evaluate(double &pobj, double &dobj, double &viol);
    int run(double *w, aps_result *res);
};

bool Solver::setup() {
    n = P.n; T = P.T;
    const int nf = P.nf;
    if (n < 1 || T < 1 || nf < 0 || !(P.kappa >= 0) || !(P.b > 1 && P.b <= 2) || !(P.gross > 0)) return false;
    N = P.w_target ? T - 1 : T;
    KB = nf + 1; K = KB + 1;
    nc = (n + CH - 1) / CH;
    ng = std::min(MAX_GROUPS, nc);
    npair = KB * (KB + 1) / 2;
    npt = npair + 2 * KB + 1;
    dim = K * N;
    bm1 = P.b - 1; half = P.b == 1.5; gross = P.gross;
    // By default use at most one thread per 1000 stock-periods; below that, synchronization dominates.
    nthreads = O.threads > 0 ? O.threads : int(std::min<long>(Pool::available(), 1 + long(n) * T / 1000));
    nthreads = std::max(1, std::min(nthreads, ng));
    pool = &Pool::get(nthreads);
    session.emplace(*pool);

    Buf *trade[] = {&spr, &cb, &a, &b, &za, &zb, &p, &q, &zp, &zq, &pi, &ia, &ib, &ip, &iq, &fa, &fb, &iS, &sig, &G,
                    &fp, &fq, &iHS, &id, &l, &v, &rp0, &rq0, &Rpi, &u, &da, &db, &dza, &dzb, &dp, &dq, &dzp, &dzq, &dpi};
    const size_t field = size_t(T) * CH + 8;  // the extra line avoids cache-set conflicts between fields
    stride = field * std::size(trade) + size_t(CH) * (4 + KB + npair);
    mem.alloc(stride * nc);
    double *base = mem.p;
    for (Buf *x : trade) { x->p = base; base += field; }
    for (Buf *x : {&al, &d2, &w0, &wT}) { x->p = base; base += CH; }
    B.p = base; BB.p = base + size_t(KB) * CH;

    std::atomic<bool> valid{true};
    each_chunk([&](int c) {
        bool ok = true;
        const int m = len(c), o = c * CH;
        const size_t so = sat(c);
        std::memset(mem.p + so, 0, stride * sizeof(double));
        for (int j = 0; j < m; ++j) {
            al[so + j] = P.alpha[o + j];
            d2[so + j] = 2 * P.kappa * P.D[o + j];
            w0[so + j] = P.w0[o + j];
            wT[so + j] = P.w_target ? P.w_target[o + j] : 0.0;
            ok = ok && std::isfinite(al[so + j]) && P.D[o + j] >= 0 && std::isfinite(d2[so + j]) &&
                 std::isfinite(w0[so + j]) && std::isfinite(wT[so + j]);
        }
        double *Bc = &B[so], *BBc = &BB[so];
        for (int j = 0; j < m; ++j) Bc[j] = 1.0;
        for (int k = 0; k < nf; ++k)
            for (int j = 0; j < m; ++j) {
                Bc[(k + 1) * CH + j] = P.X[size_t(k) * n + o + j];
                ok = ok && std::isfinite(P.X[size_t(k) * n + o + j]);
            }
        for (int k = 0, e = 0; k < KB; ++k)
            for (int h = k; h < KB; ++h, ++e)
                for (int j = 0; j < m; ++j) BBc[e * CH + j] = Bc[k * CH + j] * Bc[h * CH + j];
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < m; ++j) {
                double s = P.spread[size_t(t) * n + o + j], ci = P.impact[size_t(t) * n + o + j];
                ok = ok && s >= 0 && ci >= 0 && std::isfinite(s) && std::isfinite(ci);
                spr[at(c, t) + j] = s;
                cb[at(c, t) + j] = ci * P.b;
            }
        if (!ok) valid = false;
    });
    if (!valid) return false;

    scale_w = gross;
    for (int i = 0; i < n; ++i) scale_w = std::max({scale_w, std::fabs(P.w0[i]), P.w_target ? std::fabs(P.w_target[i]) : 0.0});

    // Bounds beyond what ||w||_1 <= gross allows are replaced by that implied range.
    lb.assign(KB, 0); ub.assign(KB, 0); fixed.assign(KB, 0);
    for (int k = 0; k < KB; ++k) {
        double mx = 1.0;
        if (k) { mx = 0; for (int i = 0; i < n; ++i) mx = std::max(mx, std::fabs(P.X[size_t(k - 1) * n + i])); }
        const double lim = 1.01 * gross * mx + 1e-12;
        if (!(P.lb[k] <= P.ub[k]) || P.lb[k] > lim || P.ub[k] < -lim) return false;
        lb[k] = std::max(P.lb[k], -lim); ub[k] = std::min(P.ub[k], lim);
        fixed[k] = ub[k] - lb[k] < 1e-11 * (1 + std::fabs(ub[k]));
    }
    Sig2.assign(KB * KB, 0.0);
    for (int i = 0; i < nf; ++i)
        for (int j = 0; j < nf; ++j) Sig2[(i + 1) * KB + j + 1] = P.kappa * (P.Sigma[i * nf + j] + P.Sigma[j * nf + i]);
    const int m = N * KB;
    for (auto *x : {&sl, &su, &yl, &yu, &r, &dr, &dsl, &dyl, &dyu, &rhor, &cl, &cu, &Ry}) x->assign(m, 0.0);
    Minv.assign(size_t(m) * KB, 0.0);
    y.assign(dim, 0.0); dy.assign(dim, 0.0);
    for (auto *x : {&gs, &dg, &cg, &Rth}) x->assign(N, 0.0);
    return true;
}

// Start from w = 0 with trades p - q absorbing w_0 and the target: dual feasible, and primal
// feasible up to exposure bounds that exclude 0.
void Solver::start() {
    double vmax = 0;
    for (int c = 0; c < nc; ++c)
        for (int j = 0; j < len(c); ++j) vmax = std::max(vmax, std::fabs(al[sat(c) + j]));
    const double th0 = 1.1 * vmax + 1e-12;
    const double del = 0.4 * gross / n;  // a = b = del uses 80% of the gross bound
    const double mu0 = del * th0;
    each_chunk([&](int c) {
        const int m = len(c);
        const size_t o = sat(c);
        for (int t = 0; t < N; ++t) {
            const size_t e = at(c, t);
            for (int j = 0; j < m; ++j) {
                a[e + j] = b[e + j] = del;
                za[e + j] = th0 - al[o + j];
                zb[e + j] = th0 + al[o + j];
            }
        }
        for (int t = 0; t < T; ++t) {
            const size_t e = at(c, t);
            for (int j = 0; j < m; ++j) {
                const double d = (t < N ? 0.0 : wT[o + j]) - (t ? 0.0 : w0[o + j]), s = spr[e + j], ci = cb[e + j];
                // x (s + cb x^{b-1}) <= 2 mu0, capped at the largest possible trade
                double x = 2 * scale_w;
                if (ci > 0) x = std::min(x, half ? std::cbrt(mu0 / ci * (mu0 / ci)) : std::pow(mu0 / ci, 1 / P.b));
                if (s > 0) x = std::min(x, mu0 / s);
                p[e + j] = std::max(d, 0.0) + x;
                q[e + j] = std::max(-d, 0.0) + x;
                zp[e + j] = std::max(s + ci * pw(p[e + j]), 1e-3 * th0);
                zq[e + j] = std::max(s + ci * pw(q[e + j]), 1e-3 * th0);
            }
        }
    });
    count = 2.0 * n * (N + T) + N;
    for (int t = 0; t < N; ++t) {
        gs[t] = 0.2 * gross;
        y[t * K + KB] = th0;
        for (int k = 0; k < KB; ++k) {
            const int e = t * KB + k;
            if (fixed[k]) { r[e] = 0.5 * (lb[k] + ub[k]); continue; }
            const double wd = ub[k] - lb[k];
            r[e] = std::min(std::max(0.0, lb[k] + 0.05 * wd), ub[k] - 0.05 * wd);
            sl[e] = r[e] - lb[k]; su[e] = ub[k] - r[e];
            yl[e] = mu0 / sl[e]; yu[e] = mu0 / su[e];
            count += 2;
        }
    }
}

// Newton blocks, their inverses' contribution to the Schur complement, and the affine rhs.
// Accumulator: [N(N+1)/2 blocks of npt][K*N: C u][N: sum 4/S][N: sum 2(ra+rb)/S][N*KB: B'w]
//              [N: sum a+b][1: complementarity]
void Solver::factor(std::vector<double> &acc) {
    const int nblk = N * (N + 1) / 2, oC = nblk * npt, oS = oC + dim, oR = oS + N, oB = oR + N, oA = oB + N * KB,
              oM = oA + N, na = oM + 1;
    sweep(acc, na, [&](int c, double *A) {
        const int m = len(c);
        const size_t o = sat(c);
        const double *Bc = &B[sat(c)], *BBc = &BB[sat(c)];
        alignas(64) double k_[CH], e_[CH], h[CH] = {}, hs[CH] = {}, ht[CH] = {};
        double comp = 0;
        // trades
        for (int t = 0; t < T; ++t) {
            const size_t e = at(c, t);
            const double *P_ = &p[e], *Q_ = &q[e], *ZP = &zp[e], *ZQ = &zq[e], *PI = &pi[e], *SP = &spr[e], *CB = &cb[e];
            double *IP = &ip[e], *IQ = &iq[e], *FP = &fp[e], *FQ = &fq[e], *IH = &iHS[e], *G_ = &G[e], *R1 = &rp0[e],
                   *R2 = &rq0[e], *RP = &Rpi[e];
            alignas(64) double pp[CH], qq[CH], wc[CH], wp[CH];
            if (half) {
                SIMD for (int j = 0; j < m; ++j) { pp[j] = std::sqrt(P_[j]); qq[j] = std::sqrt(Q_[j]); }
            } else if (bm1 == 1) {
                SIMD for (int j = 0; j < m; ++j) { pp[j] = P_[j]; qq[j] = Q_[j]; }
            } else {
                const double e1 = bm1;
                SIMD for (int j = 0; j < m; ++j) pp[j] = simd_pow(P_[j], e1);
                SIMD for (int j = 0; j < m; ++j) qq[j] = simd_pow(Q_[j], e1);
            }
            if (t < N) { SIMD for (int j = 0; j < m; ++j) wc[j] = a[e + j] - b[e + j]; }
            else { SIMD for (int j = 0; j < m; ++j) wc[j] = wT[o + j]; }
            if (t) { SIMD for (int j = 0; j < m; ++j) wp[j] = a[e - CH + j] - b[e - CH + j]; }
            else { SIMD for (int j = 0; j < m; ++j) wp[j] = w0[o + j]; }
            SIMD_R(reduction(+ : comp)) for (int j = 0; j < m; ++j) {
                const double i1 = 1 / P_[j], i2 = 1 / Q_[j], c1 = CB[j] * pp[j], c2 = CB[j] * qq[j];
                const double Hp = (bm1 * c1 + ZP[j]) * i1, Hq = (bm1 * c2 + ZQ[j]) * i2, iH = 1 / (Hp + Hq);
                IP[j] = i1; IQ[j] = i2; IH[j] = iH;
                FP[j] = Hp * iH; FQ[j] = Hq * iH; G_[j] = Hp * Hq * iH;
                R1[j] = PI[j] - SP[j] - c1; R2[j] = -PI[j] - SP[j] - c2;
                RP[j] = wc[j] - wp[j] - P_[j] + Q_[j];
                comp += P_[j] * ZP[j] + Q_[j] * ZQ[j];
            }
        }
        // positions: local elimination and tridiagonal factorization (all sums of positive terms)
        for (int t = 0; t < N; ++t) {
            const size_t e = at(c, t);
            const double *y_ = &y[t * K], th = y_[KB];
            const double *A_ = &a[e], *B_ = &b[e], *ZA = &za[e], *ZB = &zb[e], *PI = &pi[e], *G_ = &G[e];
            double *V = &v[e], *IA = &ia[e], *IB = &ib[e], *FA = &fa[e], *FB = &fb[e], *IS = &iS[e], *SG = &sig[e],
                   *ID = &id[e], *L_ = &l[e];
            SIMD for (int j = 0; j < m; ++j) V[j] = d2[o + j] * (A_[j] - B_[j]) - al[o + j] + PI[j] + y_[0];
            for (int k = 1; k < KB; ++k) {
                const double yk = y_[k], *Bk = Bc + k * CH;
                SIMD for (int j = 0; j < m; ++j) V[j] += yk * Bk[j];
            }
            if (t + 1 < T) { const double *P1 = &pi[e + CH]; SIMD for (int j = 0; j < m; ++j) V[j] -= P1[j]; }
            double s4 = 0, s2 = 0, sab = 0;
            SIMD_R(reduction(+ : comp, s4, s2, sab)) for (int j = 0; j < m; ++j) {
                const double i1 = 1 / A_[j], i2 = 1 / B_[j], Ka = ZA[j] * i1, Kb = ZB[j] * i2, is = 1 / (Ka + Kb);
                IA[j] = i1; IB[j] = i2; IS[j] = is; FA[j] = Kb * is; FB[j] = Ka * is; SG[j] = (Kb - Ka) * is;
                k_[j] = d2[o + j] + Ka * Kb * is;
                comp += A_[j] * ZA[j] + B_[j] * ZB[j];
                s4 += is; s2 += -2 * th * is; sab += A_[j] + B_[j];
            }
            A[oS + t] += 4 * s4; A[oR + t] += 2 * s2; A[oA + t] += sab;
            if (t == 0) { SIMD for (int j = 0; j < m; ++j) e_[j] = k_[j] + G_[j]; }
            else {
                const double *IDm = &id[e - CH];
                SIMD for (int j = 0; j < m; ++j) e_[j] = k_[j] + G_[j] * (e_[j] * IDm[j]);
            }
            if (t + 1 < T) {
                const double *G1 = &G[e + CH];
                SIMD for (int j = 0; j < m; ++j) { ID[j] = 1 / (e_[j] + G1[j]); L_[j] = G1[j] * ID[j]; }
            } else { SIMD for (int j = 0; j < m; ++j) { ID[j] = 1 / e_[j]; L_[j] = 0; } }
            for (int k = 0; k < KB; ++k) {
                const double *Bk = Bc + k * CH;
                double s = 0;
                SIMD_R(reduction(+ : s)) for (int j = 0; j < m; ++j) s += Bk[j] * (A_[j] - B_[j]);
                A[oB + t * KB + k] += s;
            }
        }
        A[oM] += comp;
        // Schur blocks, column s of the tridiagonal inverse from the bottom up
        for (int s = N - 1; s >= 0; --s) {
            const double *ID = &id[at(c, s)], *SS = &sig[at(c, s)];
            if (s == N - 1) { SIMD for (int j = 0; j < m; ++j) k_[j] = ID[j]; }
            else { const double *L_ = &l[at(c, s)]; SIMD for (int j = 0; j < m; ++j) k_[j] = ID[j] + L_[j] * L_[j] * k_[j]; }
            SIMD for (int j = 0; j < m; ++j) h[j] = k_[j];
            for (int t = s; t >= 0; --t) {
                if (t < s) { const double *L_ = &l[at(c, t)]; SIMD for (int j = 0; j < m; ++j) h[j] *= L_[j]; }
                const double *ST = &sig[at(c, t)];
                SIMD for (int j = 0; j < m; ++j) { hs[j] = h[j] * SS[j]; ht[j] = h[j] * ST[j]; }
                double *Q_ = A + (s * (s + 1) / 2 + t) * npt;
                dots(h, BBc, npair, Q_);
                dots(hs, Bc, KB, Q_ + npair);
                dots(ht, Bc, KB, Q_ + npair + KB);
                dots(hs, ST, 1, Q_ + npair + 2 * KB);
            }
        }
        solve_rhs(c, 0.0, false, A + oC, nullptr);
    });
}
// x = H^{-1} f for the tridiagonal blocks of chunk c; f and x are T-by-CH, may alias.
void Solver::solve_tri(int c, const double *f, double *x) const {
    const int m = len(c);
    for (int t = 0; t < N; ++t) {
        double *x1 = x + t * CH;
        const double *f1 = f + t * CH;
        if (t == 0) { SIMD for (int j = 0; j < m; ++j) x1[j] = f1[j]; continue; }
        const double *L_ = l.p + at(c, t - 1), *x0 = x1 - CH;
        SIMD for (int j = 0; j < m; ++j) x1[j] = f1[j] + L_[j] * x0[j];
    }
    for (int t = N - 1; t >= 0; --t) {
        double *x1 = x + t * CH;
        const double *ID = id.p + at(c, t), *L_ = l.p + at(c, t), *x2 = x1 + CH;
        if (t == N - 1) { SIMD for (int j = 0; j < m; ++j) x1[j] *= ID[j]; }
        else { SIMD for (int j = 0; j < m; ++j) x1[j] = x1[j] * ID[j] + L_[j] * x2[j]; }
    }
}

double *scratch(size_t n) {
    static thread_local Mem s;
    static thread_local size_t cap = 0;
    if (cap < n) { s.alloc(n); cap = n; }
    return s.p;
}

// Per-stock right-hand side f (kept in u) for centering target smu, and C H^{-1} f.
// With corr, the stored affine direction supplies the second-order term.
void Solver::solve_rhs(int c, double smu, bool corr, double *Cu, double *s2) {
    const int m = len(c);
    const double *Bc = &B[sat(c)];
    double *x = scratch(size_t(T + 2) * CH);
    alignas(64) double gam[CH];
    for (int t = 0; t < T; ++t) {
        const size_t e = at(c, t);
        const double *G_ = &G[e], *RP = &Rpi[e], *FP = &fp[e], *FQ = &fq[e], *R1 = &rp0[e], *R2 = &rq0[e];
        if (corr) {
            const double *IP = &ip[e], *IQ = &iq[e], *D1 = &dp[e], *Z1 = &dzp[e], *D2 = &dq[e], *Z2 = &dzq[e];
            SIMD for (int j = 0; j < m; ++j) {
                const double r1 = R1[j] + IP[j] * (smu - D1[j] * Z1[j]), r2 = R2[j] + IQ[j] * (smu - D2[j] * Z2[j]);
                gam[j] = G_[j] * RP[j] - FQ[j] * r1 + FP[j] * r2;
            }
        } else {
            SIMD for (int j = 0; j < m; ++j) gam[j] = G_[j] * RP[j] - FQ[j] * R1[j] + FP[j] * R2[j];
        }
        if (t) { double *U = &u[e - CH]; SIMD for (int j = 0; j < m; ++j) U[j] += gam[j]; }
        if (t == N) break;
        const double th = y[t * K + KB];
        const double *V = &v[e], *FA = &fa[e], *FB = &fb[e];
        double *U = &u[e];
        if (corr) {
            const double *IA = &ia[e], *IB = &ib[e], *D1 = &da[e], *Z1 = &dza[e], *D2 = &db[e], *Z2 = &dzb[e], *IS = &iS[e];
            double s = 0;
            SIMD_R(reduction(+ : s)) for (int j = 0; j < m; ++j) {
                const double r1 = -V[j] - th + IA[j] * (smu - D1[j] * Z1[j]), r2 = V[j] - th + IB[j] * (smu - D2[j] * Z2[j]);
                U[j] = FA[j] * r1 - FB[j] * r2 - gam[j];
                s += (r1 + r2) * IS[j];
            }
            s2[t] += 2 * s;
        } else {
            SIMD for (int j = 0; j < m; ++j) U[j] = FA[j] * (-V[j] - th) - FB[j] * (V[j] - th) - gam[j];
        }
    }
    solve_tri(c, &u[at(c, 0)], x);
    for (int t = 0; t < N; ++t) {
        const double *xt = x + t * CH, *SG = &sig[at(c, t)];
        for (int k = 0; k < KB; ++k) {
            const double *Bk = Bc + k * CH;
            double s = 0;
            SIMD_R(reduction(+ : s)) for (int j = 0; j < m; ++j) s += Bk[j] * xt[j];
            Cu[t * K + k] += s;
        }
        double s = 0;
        SIMD_R(reduction(+ : s)) for (int j = 0; j < m; ++j) s += SG[j] * xt[j];
        Cu[t * K + KB] += s;
    }
}

bool Solver::schur(const std::vector<double> &acc) {
    const int nblk = N * (N + 1) / 2, oS = nblk * npt + dim;
    S.assign(size_t(dim) * dim, 0.0);
    for (int s = 0; s < N; ++s)
        for (int t = 0; t <= s; ++t) {
            const double *Q_ = &acc[size_t(s * (s + 1) / 2 + t) * npt];
            auto set = [&](int i, int j, double x) { S[(s * K + i) + size_t(t * K + j) * dim] = x; };
            for (int k = 0, e = 0; k < KB; ++k)
                for (int h = k; h < KB; ++h, ++e) { set(k, h, Q_[e]); set(h, k, Q_[e]); }
            for (int k = 0; k < KB; ++k) { set(KB, k, Q_[npair + k]); set(k, KB, Q_[npair + KB + k]); }
            set(KB, KB, Q_[npair + 2 * KB]);
        }
    std::vector<double> M(KB * KB), col(KB);
    std::vector<int> fr;
    for (int k = 0; k < KB; ++k) if (!fixed[k]) fr.push_back(k);
    const int nf = int(fr.size());
    for (int t = 0; t < N; ++t) {
        for (int i = 0; i < nf; ++i)
            for (int j = 0; j < nf; ++j) M[i + j * nf] = Sig2[fr[i] * KB + fr[j]];
        for (int i = 0; i < nf; ++i) {
            const int e = t * KB + fr[i];
            M[i + i * nf] += yl[e] / sl[e] + yu[e] / su[e];
        }
        if (nf && !cholesky(M.data(), nf)) return false;
        double *Mi = &Minv[size_t(t) * KB * KB];
        for (int j = 0; j < nf; ++j) {
            std::fill(col.begin(), col.end(), 0.0);
            col[j] = 1;
            chol_solve(M.data(), nf, col.data());
            for (int i = 0; i < nf; ++i) Mi[fr[j] * KB + fr[i]] = col[i];
        }
        for (int j = 0; j < KB; ++j)
            for (int i = 0; i < KB; ++i) S[(t * K + i) + size_t(t * K + j) * dim] += Mi[j * KB + i];
        S[size_t(t * K + KB) * (dim + 1)] += acc[oS + t] + gs[t] / y[t * K + KB];
    }
    return cholesky(S.data(), dim);
}

void Solver::small_solve(const double *Cu, const double *s2, double smu, bool corr) {
    rhs.assign(Cu, Cu + dim);
    for (int t = 0; t < N; ++t) {
        const double *y_ = &y[t * K];
        for (int k = 0; k < KB; ++k) {
            const int e = t * KB + k;
            double g = y_[k];
            for (int h = 0; h < KB; ++h) g -= Sig2[k * KB + h] * r[t * KB + h];
            if (!fixed[k]) {
                cl[e] = smu - (corr ? dsl[e] * dyl[e] : 0.0);
                cu[e] = smu + (corr ? dsl[e] * dyu[e] : 0.0);
                g += cl[e] / sl[e] - cu[e] / su[e];
            }
            rhor[e] = g;
        }
        for (int k = 0; k < KB; ++k) {
            double s = Ry[t * KB + k];
            for (int h = 0; h < KB; ++h) s -= Minv[(size_t(t) * KB + h) * KB + k] * rhor[t * KB + h];
            rhs[t * K + k] += s;
        }
        cg[t] = smu - (corr ? dg[t] * dy[t * K + KB] : 0.0);
        rhs[t * K + KB] += Rth[t] + s2[t] + cg[t] / y_[KB] - gs[t];
    }
    dy = rhs;
    chol_solve(S.data(), dim, dy.data());
    for (int t = 0; t < N; ++t) {
        for (int k = 0; k < KB; ++k) {
            const int e = t * KB + k;
            double s = 0;
            for (int h = 0; h < KB; ++h) s += Minv[(size_t(t) * KB + h) * KB + k] * (dy[t * K + h] + rhor[t * KB + h]);
            dr[e] = s;
        }
        for (int k = 0; k < KB; ++k) {
            const int e = t * KB + k;
            if (fixed[k]) continue;
            dsl[e] = dr[e];
            dyl[e] = (cl[e] - yl[e] * dr[e]) / sl[e] - yl[e];
            dyu[e] = (cu[e] + yu[e] * dr[e]) / su[e] - yu[e];
        }
        dg[t] = cg[t] / y[t * K + KB] - gs[t] - gs[t] / y[t * K + KB] * dy[t * K + KB];
    }
}

// Back-substitution. rp/rd: largest -dx/x over primal/dual variables; cross: sum dx dz.
void Solver::direction(double smu, bool corr, double &rp, double &rd, double &cross) {
    std::vector<double> acc;
    sweep_max(acc, 3, [&](int c, double *A) {
        const int m = len(c);
        const double *Bc = &B[sat(c)];
        double *x = scratch(size_t(T + 2) * CH);
        for (int t = 0; t < N; ++t) {
            const double *y_ = &dy[t * K], *U = &u[at(c, t)], *SG = &sig[at(c, t)];
            double *xt = x + t * CH;
            SIMD for (int j = 0; j < m; ++j) xt[j] = U[j] - y_[KB] * SG[j] - y_[0];
            for (int k = 1; k < KB; ++k) {
                const double yk = y_[k], *Bk = Bc + k * CH;
                SIMD for (int j = 0; j < m; ++j) xt[j] -= yk * Bk[j];
            }
        }
        solve_tri(c, x, x);
        double mp = A[0], md = A[1], cr = 0;
        const double w2 = corr ? 1.0 : 0.0;
        for (int t = 0; t < N; ++t) {
            const size_t e = at(c, t);
            const double th = y[t * K + KB], dth = dy[t * K + KB];
            const double *xt = x + t * CH, *IA = &ia[e], *IB = &ib[e], *FA = &fa[e], *FB = &fb[e], *IS = &iS[e],
                         *ZA = &za[e], *ZB = &zb[e];
            double *D1 = &da[e], *D2 = &db[e], *Z1 = &dza[e], *Z2 = &dzb[e];
            SIMD_R(reduction(max : mp, md) reduction(+ : cr)) for (int j = 0; j < m; ++j) {
                const double c1 = smu - w2 * D1[j] * Z1[j], c2 = smu - w2 * D2[j] * Z2[j];
                const double h = ((c1 * IA[j] + c2 * IB[j]) - 2 * th - 2 * dth) * IS[j];
                const double d1 = FA[j] * xt[j] + h, d2_ = h - FB[j] * xt[j];
                const double z1 = IA[j] * (c1 - ZA[j] * d1) - ZA[j], z2 = IB[j] * (c2 - ZB[j] * d2_) - ZB[j];
                D1[j] = d1; D2[j] = d2_; Z1[j] = z1; Z2[j] = z2;
                const double q1 = -d1 * IA[j], q2 = -d2_ * IB[j], q3 = -z1 / ZA[j], q4 = -z2 / ZB[j];
                const double qa = q1 > q2 ? q1 : q2, qb = q3 > q4 ? q3 : q4;
                mp = mp > qa ? mp : qa; md = md > qb ? md : qb;
                cr += d1 * z1 + d2_ * z2;
            }
        }
        for (int t = 0; t < T; ++t) {
            const size_t e = at(c, t);
            const double *xt = x + t * CH, *RP = &Rpi[e], *R1 = &rp0[e], *R2 = &rq0[e], *IP = &ip[e], *IQ = &iq[e],
                         *FP = &fp[e], *FQ = &fq[e], *G_ = &G[e], *IH = &iHS[e], *ZP = &zp[e], *ZQ = &zq[e];
            double *D1 = &dp[e], *D2 = &dq[e], *Z1 = &dzp[e], *Z2 = &dzq[e], *DP = &dpi[e];
            alignas(64) double del[CH];
            if (t == 0) { SIMD for (int j = 0; j < m; ++j) del[j] = xt[j] + RP[j]; }
            else if (t < N) { SIMD for (int j = 0; j < m; ++j) del[j] = xt[j] - xt[j - CH] + RP[j]; }
            else { SIMD for (int j = 0; j < m; ++j) del[j] = -xt[j - CH] + RP[j]; }
            if (N == 0) { SIMD for (int j = 0; j < m; ++j) del[j] = RP[j]; }
            SIMD_R(reduction(max : mp, md) reduction(+ : cr)) for (int j = 0; j < m; ++j) {
                const double c1 = smu - w2 * D1[j] * Z1[j], c2 = smu - w2 * D2[j] * Z2[j];
                const double r1 = R1[j] + IP[j] * c1, r2 = R2[j] + IQ[j] * c2;
                const double h = (r1 + r2) * IH[j], d1 = h + FQ[j] * del[j], d2_ = h - FP[j] * del[j];
                DP[j] = G_[j] * del[j] - FQ[j] * r1 + FP[j] * r2;
                const double z1 = IP[j] * (c1 - ZP[j] * d1) - ZP[j], z2 = IQ[j] * (c2 - ZQ[j] * d2_) - ZQ[j];
                D1[j] = d1; D2[j] = d2_; Z1[j] = z1; Z2[j] = z2;
                const double q1 = -d1 * IP[j], q2 = -d2_ * IQ[j], q3 = -z1 / ZP[j], q4 = -z2 / ZQ[j];
                const double qa = q1 > q2 ? q1 : q2, qb = q3 > q4 ? q3 : q4;
                mp = mp > qa ? mp : qa; md = md > qb ? md : qb;
                cr += d1 * z1 + d2_ * z2;
            }
        }
        A[0] = mp; A[1] = md; A[2] += cr;
    });
    rp = acc[0]; rd = acc[1]; cross = acc[2];
    for (int t = 0; t < N; ++t) {
        rp = std::max(rp, -dg[t] / gs[t]);
        rd = std::max(rd, -dy[t * K + KB] / y[t * K + KB]);
        cross += dg[t] * dy[t * K + KB];
        for (int k = 0; k < KB; ++k) {
            const int e = t * KB + k;
            if (fixed[k]) continue;
            rp = std::max({rp, -dsl[e] / sl[e], dsl[e] / su[e]});
            rd = std::max({rd, -dyl[e] / yl[e], -dyu[e] / yu[e]});
            cross += dsl[e] * dyl[e] - dsl[e] * dyu[e];
        }
    }
}

void Solver::step(double ap, double ad) {
    each_chunk([&](int c) {
        const int m = len(c);
        for (int t = 0; t < T; ++t) {
            const size_t e = at(c, t);
            auto upd = [&](Buf &x, Buf &d, double al_) {
                double *X_ = &x[e];
                const double *D_ = &d[e];
                SIMD for (int j = 0; j < m; ++j) X_[j] += al_ * D_[j];
            };
            if (t < N) { upd(a, da, ap); upd(b, db, ap); upd(za, dza, ad); upd(zb, dzb, ad); }
            upd(p, dp, ap); upd(q, dq, ap); upd(zp, dzp, ad); upd(zq, dzq, ad); upd(pi, dpi, ad);
        }
    });
    for (int i = 0; i < dim; ++i) y[i] += ad * dy[i];
    for (int t = 0; t < N; ++t) gs[t] += ap * dg[t];
    for (int e = 0; e < N * KB; ++e) {
        if (fixed[e % KB]) continue;
        r[e] += ap * dr[e]; sl[e] += ap * dsl[e]; su[e] -= ap * dsl[e];
        yl[e] += ad * dyl[e]; yu[e] += ad * dyu[e];
    }
}

// Objective and violation of w = a - b, and the Lagrangian bound at (y, theta, pi).
// The bound holds for any multipliers with theta >= 0: every inner minimum is exact or
// taken over a superset of the feasible range.
void Solver::evaluate(double &pobj, double &dobj, double &viol) {
    std::vector<double> acc;
    const int na = 2 + (KB + 1) * T;  // [primal][dual][per period: |w|_1, B'w]
    const double wmax = gross, dmax = gross + scale_w;
    sweep(acc, na, [&](int c, double *A) {
        const int m = len(c);
        const size_t o = sat(c);
        const double *Bc = &B[sat(c)];
        alignas(64) double w[CH], wp[CH], vv[CH];
        SIMD for (int j = 0; j < m; ++j) wp[j] = w0[o + j];
        double f = 0, g = 0;
        for (int t = 0; t < T; ++t) {
            const size_t e = at(c, t);
            const double *PI = &pi[e], *SP = &spr[e], *CB = &cb[e];
            if (t < N) { SIMD for (int j = 0; j < m; ++j) w[j] = a[e + j] - b[e + j]; }
            else { SIMD for (int j = 0; j < m; ++j) w[j] = wT[o + j]; }
            double l1 = 0;
            SIMD_R(reduction(+ : f, l1)) for (int j = 0; j < m; ++j) {
                f += (0.5 * d2[o + j] * w[j] - al[o + j]) * w[j];
                l1 += std::fabs(w[j]);
            }
            A[2 + t * K] += l1;
            for (int k = 0; k < KB; ++k) {
                double s = 0;
                const double *Bk = Bc + k * CH;
                SIMD_R(reduction(+ : s)) for (int j = 0; j < m; ++j) s += Bk[j] * w[j];
                A[2 + t * K + 1 + k] += s;
            }
            for (int j = 0; j < m; ++j) {
                const double d = std::fabs(w[j] - wp[j]), ci = CB[j] / P.b;
                f += d * (SP[j] + ci * pw(d));
                const double ex = std::fabs(PI[j]) - SP[j];
                if (ex > 0) {
                    double x = dmax;
                    if (CB[j] > 0) x = std::min(x, half ? (ex / CB[j]) * (ex / CB[j]) : std::pow(ex / CB[j], 1 / bm1));
                    g += x * (ci * pw(x) - ex);
                }
                wp[j] = w[j];
            }
            if (t == 0) { SIMD_R(reduction(- : g)) for (int j = 0; j < m; ++j) g -= PI[j] * w0[o + j]; }
            if (t == N) {
                SIMD_R(reduction(+ : g)) for (int j = 0; j < m; ++j)
                    g += (PI[j] - al[o + j] + 0.5 * d2[o + j] * wT[o + j]) * wT[o + j];
                continue;
            }
            const double *y_ = &y[t * K], th = y_[KB];
            SIMD for (int j = 0; j < m; ++j) vv[j] = PI[j] - al[o + j] - (t + 1 < T ? pi[e + CH + j] : 0.0);
            for (int k = 0; k < KB; ++k) {
                const double yk = y_[k], *Bk = Bc + k * CH;
                SIMD for (int j = 0; j < m; ++j) vv[j] += yk * Bk[j];
            }
            SIMD_R(reduction(+ : g)) for (int j = 0; j < m; ++j) {
                const double ex = std::fabs(vv[j]) - th, H = d2[o + j];
                const double x = ex > H * wmax ? wmax : (ex > 0 ? ex / H : 0.0);
                g += (ex > 0 ? 1.0 : 0.0) * x * (0.5 * H * x - ex);
            }
        }
        A[0] += f; A[1] += g;
    });
    pobj = acc[0]; dobj = acc[1]; viol = 0;
    for (int t = 0; t < T; ++t) {
        const double *q_ = &acc[2 + t * K], *Bw = q_ + 1;
        double risk = 0;
        for (int i = 0; i < KB; ++i)
            for (int j = 0; j < KB; ++j) risk += 0.5 * Bw[i] * Sig2[i * KB + j] * Bw[j];
        pobj += risk;
        viol = std::max(viol, q_[0] - gross);
        for (int k = 0; k < KB; ++k) viol = std::max({viol, P.lb[k] - Bw[k], Bw[k] - P.ub[k]});
        if (t == N) { dobj += risk; continue; }
        // min over the exposure box of  kappa u'Sigma u - y'r, risk linearized at the iterate r
        for (int k = 0; k < KB; ++k) {
            double g = 0;
            for (int h = 0; h < KB; ++h) g += Sig2[k * KB + h] * r[t * KB + h];
            dobj -= 0.5 * g * r[t * KB + k];
            g -= y[t * K + k];
            dobj += std::min(g * lb[k], g * ub[k]);
        }
        dobj -= y[t * K + KB] * gross;
    }
}

int Solver::run(double *w, aps_result *res) {
    int status = APS_MAX_ITER, it = 0;
    double pobj = 0, dobj = 0, viol = 0, bmax = gross;
    for (int k = 0; k < KB; ++k)
        for (double x : {P.lb[k], P.ub[k]})
            if (std::isfinite(x)) bmax = std::max(bmax, std::fabs(x));
    auto done = [&] {
        const double g = pobj - dobj;
        return viol <= O.tol_feas * (1 + bmax) && std::fabs(g) <= O.tol_gap * std::max(1.0, std::min(std::fabs(pobj), std::fabs(dobj)));
    };
    std::vector<double> acc, acc2;
    if (P.w_target) {  // the final period is data: check it before iterating
        double l1 = 0, v = 0;
        for (int i = 0; i < n; ++i) l1 += std::fabs(P.w_target[i]);
        v = l1 - gross;
        for (int k = 0; k < KB; ++k) {
            double x = 0;
            for (int i = 0; i < n; ++i) x += (k ? P.X[size_t(k - 1) * n + i] : 1.0) * P.w_target[i];
            v = std::max({v, P.lb[k] - x, x - P.ub[k]});
        }
        if (v > O.tol_feas * (1 + bmax)) return res->status = APS_INVALID;
    }
    if (N == 0) {
        evaluate(pobj, dobj, viol);
        dobj = pobj;
        status = APS_OPTIMAL;
    } else {
        start();
    }
    if (O.verbose) std::printf("%4s %14s %14s %9s %9s %9s %7s %7s\n", "it", "pobj", "dobj", "gap", "viol", "mu", "ap", "ad");
    double ap = 0, ad = 0;
    for (; N > 0; ++it) {
        factor(acc);
        const int nblk = N * (N + 1) / 2, oC = nblk * npt, oR = oC + dim + N, oB = oR + N, oA = oB + N * KB;
        double comp = acc[oA + N];
        for (int t = 0; t < N; ++t) {
            Rth[t] = acc[oA + t] + gs[t] - gross;
            comp += gs[t] * y[t * K + KB];
            for (int k = 0; k < KB; ++k) {
                const int e = t * KB + k;
                Ry[e] = acc[oB + e] - r[e];
                comp += sl[e] * yl[e] + su[e] * yu[e];
            }
        }
        mu = comp / count;
        if (!std::isfinite(mu)) { status = APS_NUMERICAL; break; }
        if (O.verbose || comp < 10 * O.tol_gap * std::max(1.0, std::fabs(pobj)) || it >= O.max_iter) {
            evaluate(pobj, dobj, viol);
            if (O.verbose)
                std::printf("%4d %14.8e %14.8e %9.2e %9.2e %9.2e %7.4f %7.4f\n", it, pobj, dobj, pobj - dobj, viol, mu, ap, ad);
            if (done()) { status = APS_OPTIMAL; break; }
            if (it >= O.max_iter) break;
        }
        if (!schur(acc)) { status = APS_NUMERICAL; break; }
        double rp, rd, cross;
        small_solve(&acc[oC], &acc[oR], 0.0, false);
        direction(0.0, false, rp, rd, cross);
        ap = std::min(1.0, 1 / std::max(rp, 1e-300)); ad = std::min(1.0, 1 / std::max(rd, 1e-300));
        // x dz + z dx = -xz along the affine direction
        const double a1 = std::min(ap, ad), mua = (comp * (1 - a1) + a1 * a1 * cross) / count;
        const double rat = std::max(0.0, mua / mu), sg = rat * rat * rat;
        const int nd = dim;
        sweep(acc2, nd + N, [&](int c, double *A) { solve_rhs(c, sg * mu, true, A, A + nd); });
        small_solve(acc2.data(), acc2.data() + nd, sg * mu, true);
        direction(sg * mu, true, rp, rd, cross);
        const double tau = std::max(0.9, 1 - 0.1 * std::sqrt(rat));
        ap = std::min(1.0, tau / std::max(rp, 1e-300)); ad = std::min(1.0, tau / std::max(rd, 1e-300));
        if (!(std::isfinite(rp) && std::isfinite(rd) && std::isfinite(cross))) { status = APS_NUMERICAL; break; }
        step(ap, ad);
    }
    if (status == APS_NUMERICAL) evaluate(pobj, dobj, viol);  // report the point that is returned
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < n; ++i) {
            const size_t e = at(i / CH, t) + i % CH;
            w[size_t(t) * n + i] = t < N ? a[e] - b[e] : P.w_target[i];
        }
    res->status = status; res->iterations = it;
    res->pobj = pobj; res->dobj = dobj; res->viol = viol;
    return status;
}

}  // namespace

extern "C" void aps_default_options(aps_options *o) {
    o->tol_feas = 1e-8; o->tol_gap = 1e-8; o->max_iter = 200; o->threads = 0; o->verbose = 0;
    o->method = APS_AUTO;
}

extern "C" int aps_solve_warm(const aps_problem *prob, const aps_options *opt, double *dual, double *w, aps_result *res) {
    const auto t0 = std::chrono::steady_clock::now();
    aps_options o;
    if (opt) o = *opt; else aps_default_options(&o);
    *res = aps_result{};
    if (o.method == APS_IPM || !dual_solve(*prob, o, dual, w, res)) {
        if (dual) std::fill(dual, dual + std::max(prob->nf, 0) + 2, 0.0);
        res->method = APS_IPM;
        Solver s(*prob, o);
        if (!s.setup()) res->status = APS_INVALID;
        else s.run(w, res);
    }
    res->solve_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res->status;
}

extern "C" int aps_solve(const aps_problem *prob, const aps_options *opt, double *w, aps_result *res) {
    return aps_solve_warm(prob, opt, nullptr, w, res);
}
