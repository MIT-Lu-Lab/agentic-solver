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

// Proximal Newton method on the dual of the single-period problem. See docs/algorithm.md.
//
// With multipliers y for r = [1 X]'w and theta for the gross bound, the minimization over w
// separates into one-dimensional problems that are solved in closed form (b = 1.5, 2) or by a few
// Newton steps. The dual has K = nf + 2 variables. Its Hessian involves only the stocks that are
// neither at w = 0 nor at w = w_0, usually a few dozen.
#include "dual.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include "simd.h"

namespace {

constexpr int CH = 64;
constexpr int MAX_EVAL = 80;  // then give up

struct Dual {
    const aps_problem &P;
    const int n, nf, KB, K;
    const double bm1, g;
    // Stocks are mirrored so that w_0 >= 0: every array below holds sign * (original).
    std::unique_ptr<double, decltype(&std::free)> mem{nullptr, &std::free};
    double *a, *H, *sp, *cb, *w0, *sg, *B;  // B: n x KB
    double *pw0, *T0, *C0;       // w0^(b-1); H w0 + cb w0^(b-1); cost of trading to zero
    double *w, *h;               // minimizer, 1 / curvature (0 at a kink)
    double *dx;                  // trade w - w0 before rounding: for b near 1 it can be far below eps * w0
    std::vector<double> Q, lb, ub;  // risk term r'Qr/2 and box on r
    size_t ld;

    explicit Dual(const aps_problem &P_)
        : P(P_), n(P_.n), nf(P_.nf), KB(P_.nf + 1), K(P_.nf + 2), bm1(P_.b - 1), g(P_.gross) {}

    bool setup() {
        if (n < 1 || nf < 0 || !(P.b > 1 && P.b <= 2) || !(g > 0)) return false;
        ld = (size_t(n) + CH - 1) / CH * CH;
        mem.reset(static_cast<double *>(std::aligned_alloc(64, ld * (12 + KB) * sizeof(double))));
        if (!mem) return false;
        double *m = mem.get();
        for (double **q : {&a, &H, &sp, &cb, &w0, &sg, &pw0, &T0, &C0, &w, &h, &dx}) { *q = m; m += ld; }
        B = m;
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            const double s = P.w0[i] < 0 ? -1.0 : 1.0;
            sg[i] = s;
            a[i] = s * P.alpha[i];
            H[i] = 2 * P.kappa * P.D[i];
            sp[i] = P.spread[i];
            cb[i] = P.b * P.impact[i];
            w0[i] = s * P.w0[i];
            pw0[i] = power(w0[i]);
            T0[i] = H[i] * w0[i] + cb[i] * pw0[i];
            C0[i] = w0[i] * (sp[i] + P.impact[i] * pw0[i]);
            B[i] = s;
            ok = ok && H[i] > 1e-300 && std::isfinite(H[i]) && sp[i] >= 0 && cb[i] >= 0 && std::isfinite(a[i] + sp[i] + T0[i] + C0[i]);
        }
        for (int k = 0; k < nf; ++k) {
            const double *X = P.X + size_t(k) * n;
            double *b = B + size_t(k + 1) * ld, s = 0;
            SIMD_R(reduction(+ : s)) for (int i = 0; i < n; ++i) { b[i] = sg[i] * X[i]; s += std::fabs(X[i]); }
            ok = ok && std::isfinite(s);
        }
        lb.resize(KB); ub.resize(KB);
        for (int k = 0; k < KB; ++k) {
            double mx = 0;
            const double *b = B + size_t(k) * ld;
            SIMD_R(reduction(max : mx)) for (int i = 0; i < n; ++i) mx = mx > std::fabs(b[i]) ? mx : std::fabs(b[i]);
            const double lim = 1.01 * g * mx + 1e-12;  // implied by the gross bound
            ok = ok && P.lb[k] <= P.ub[k] && P.lb[k] <= lim && P.ub[k] >= -lim;
            lb[k] = std::max(P.lb[k], -lim); ub[k] = std::min(P.ub[k], lim);
        }
        Q.assign(size_t(KB) * KB, 0.0);
        for (int i = 0; i < nf; ++i)
            for (int j = 0; j < nf; ++j) Q[(i + 1) * KB + j + 1] = P.kappa * (P.Sigma[i * nf + j] + P.Sigma[j * nf + i]);
        return ok && convex();
    }

    // The bound from risk_part() needs a convex risk term: try a Cholesky factorization.
    bool convex() const {
        std::vector<double> L(Q);
        for (int j = 1; j < KB; ++j)
            for (int i = j; i < KB; ++i) {
                double t = L[i * KB + j];
                for (int k = 1; k < j; ++k) t -= L[i * KB + k] * L[j * KB + k];
                if (i == j && !(t > 0 && std::isfinite(t))) return false;
                L[i * KB + j] = i == j ? std::sqrt(t) : t / L[j * KB + j];
            }
        return true;
    }

    double power(double x) const { return bm1 == 0.5 ? std::sqrt(x) : (bm1 == 1 ? x : std::pow(x, bm1)); }

    // Trade size x with H x + cb x^(b-1) = R > 0, x^(b-1), and 1 / (derivative of the left side).
    void root(const double *R, const double *Hc, const double *cbc, double *xc, double *pc, double *hc, int m) const {
        if (bm1 == 0.5) {
            SIMD for (int j = 0; j < m; ++j) {
                const double q = 2 * R[j] / (cbc[j] + std::sqrt(cbc[j] * cbc[j] + 4 * Hc[j] * R[j]));
                pc[j] = q;
                xc[j] = q * q;
                hc[j] = 2 * q / (2 * q * Hc[j] + cbc[j]);
            }
        } else if (bm1 == 1) {
            SIMD for (int j = 0; j < m; ++j) {
                hc[j] = 1 / (Hc[j] + cbc[j]);
                pc[j] = xc[j] = R[j] * hc[j];
            }
        } else {
            // In q = x^(b-1) the equation is convex and increasing, so Newton's method descends
            // monotonically from the upper bound min(R/cb, (R/H)^(b-1)).
            const double e = bm1, ie = 1 / bm1;
            alignas(64) double s[CH];
            SIMD for (int j = 0; j < m; ++j) s[j] = simd_pow(R[j] / Hc[j], e);
            SIMD for (int j = 0; j < m; ++j) {
                const double u = R[j] / (cbc[j] + 1e-300);
                pc[j] = u < s[j] ? u : s[j];
            }
            for (int it = 0; it < 40; ++it) {
                double worst = 0;
                SIMD for (int j = 0; j < m; ++j) s[j] = Hc[j] * simd_pow(pc[j], ie - 1);
                SIMD_R(reduction(max : worst)) for (int j = 0; j < m; ++j) {
                    const double d = ((s[j] + cbc[j]) * pc[j] - R[j]) / (ie * s[j] + cbc[j] + 1e-300);
                    const double c = d > 0 ? d : 0.0;
                    worst = worst > c / pc[j] ? worst : c / pc[j];
                    pc[j] -= c;
                }
                if (worst < 1e-9) break;  // the step just taken squares this error
            }
            SIMD for (int j = 0; j < m; ++j) xc[j] = simd_pow(pc[j], ie);
            SIMD for (int j = 0; j < m; ++j) hc[j] = xc[j] / (Hc[j] * xc[j] + e * cbc[j] * pc[j]);
        }
    }

    // Minimizer over w at z = (y, theta). Fills w and h; returns the separable part of the dual
    // function and s = ([1 X]'w, |w|_1).
    double primal(const double *z, double *s) {
        const double th = z[KB], ib = 1 / P.b;
        double val = 0, l1 = 0;
        std::fill(s, s + K, 0.0);
        for (int i0 = 0; i0 < n; i0 += CH) {
            const int m = std::min(CH, n - i0);
            const double *Hc = H + i0, *sc = sp + i0, *cc = cb + i0, *wc = w0 + i0, *tc = T0 + i0, *zc = C0 + i0;
            double *W = w + i0, *hh = h + i0, *dd = dx + i0;
            alignas(64) double v[CH], R[CH], dir[CH];
            SIMD for (int j = 0; j < m; ++j) v[j] = a[i0 + j];
            for (int k = 0; k < KB; ++k) {
                const double *b = B + size_t(k) * ld + i0, yk = z[k];
                if (yk == 0) continue;
                SIMD for (int j = 0; j < m; ++j) v[j] -= yk * b[j];
            }
            // Most stocks stay at w0 (dir = 0) or are sold completely (dir = -2). The others buy
            // (1) or sell, stopping before or passing through zero (-1), with marginal gain R.
            double sum = 0, moving = 0, held = 0;
            SIMD_R(reduction(+ : sum, moving, held)) for (int j = 0; j < m; ++j) {
                const double Ru = v[j] - Hc[j] * wc[j] - sc[j] - th, Rd = Hc[j] * wc[j] - v[j] - sc[j] + th, Rn = Rd - 2 * th;
                const double down = Rd <= tc[j] ? Rd : (Rn > tc[j] ? Rn : 0.0);
                const double sell = Rd > 0 ? (down > 0 ? -1.0 : -2.0) : 0.0;
                dir[j] = Ru > 0 ? 1.0 : sell;
                R[j] = Ru > 0 ? Ru : down;
                const double keep = dir[j] == 0.0 ? wc[j] : 0.0;
                W[j] = keep; dd[j] = keep - wc[j]; hh[j] = 0.0;
                sum += (0.5 * Hc[j] * keep - v[j] + th) * keep + (dir[j] == -2.0 ? zc[j] : 0.0);
                moving += dir[j] == 1.0 || dir[j] == -1.0 ? 1.0 : 0.0;
                held += keep;
            }
            val += sum; l1 += held;
            if (moving > 0) {
                int ix[CH], c = 0;
                alignas(64) double Rm[CH], Hm[CH], cm[CH], xm[CH], pm[CH], hm[CH];
                for (int j = 0; j < m; ++j)
                    if (dir[j] == 1.0 || dir[j] == -1.0) { ix[c] = j; Rm[c] = R[j]; Hm[c] = Hc[j]; cm[c++] = cc[j]; }
                root(Rm, Hm, cm, xm, pm, hm, c);
                for (int e = 0; e < c; ++e) {
                    const int j = ix[e];
                    const double wj = wc[j] + dir[j] * xm[e];
                    W[j] = wj; dd[j] = dir[j] * xm[e];
                    hh[j] = wj != 0 ? hm[e] : 0.0;
                    val += (0.5 * Hc[j] * wj - v[j]) * wj + xm[e] * (sc[j] + ib * cc[j] * pm[e]) + th * std::fabs(wj);
                    l1 += std::fabs(wj);
                }
            }
            if (held > 0) {
                for (int k = 0; k < KB; ++k) {
                    const double *b = B + size_t(k) * ld + i0;
                    double t = 0;
                    SIMD_R(reduction(+ : t)) for (int j = 0; j < m; ++j) t += b[j] * W[j];
                    s[k] += t;
                }
            } else if (moving > 0) {
                for (int j = 0; j < m; ++j)
                    if (W[j] != 0) for (int k = 0; k < KB; ++k) s[k] += B[size_t(k) * ld + i0 + j] * W[j];
            }
        }
        s[KB] = l1;
        return val;
    }

    // Lower bound on min over the box of r'Qr/2 - y'r, exact at the minimizer, which is left in r.
    double risk_part(const double *y, double *r) const {
        r[0] = y[0] > 0 ? ub[0] : (y[0] < 0 ? lb[0] : std::min(std::max(0.0, lb[0]), ub[0]));
        for (int k = 1; k < KB; ++k) r[k] = std::min(std::max(r[k], lb[k]), ub[k]);
        for (int it = 0; it < 500; ++it) {
            double ch = 0;
            for (int k = 1; k < KB; ++k) {
                double t = y[k];
                for (int l = 1; l < KB; ++l) if (l != k) t -= Q[k * KB + l] * r[l];
                t = std::min(std::max(t / Q[k * KB + k], lb[k]), ub[k]);
                ch = std::max(ch, std::fabs(t - r[k]));
                r[k] = t;
            }
            if (ch < 1e-15) break;
        }
        double v = 0;
        for (int k = 0; k < KB; ++k) {
            double q = 0;
            for (int l = 0; l < KB; ++l) q += Q[k * KB + l] * r[l];
            v -= 0.5 * q * r[k];
            q -= y[k];
            v += std::min(q * lb[k], q * ub[k]);
        }
        return v;
    }

    double value(const double *z, double *s, double *r) { return primal(z, s) + risk_part(z, r) - z[KB] * g; }

    // Newton model: maximize G'd - d'Vd/2 plus the exact box and theta >= 0 terms, by active sets.
    // Unknowns are the new z and the exposures r; st[k] = -1, 0, 1: r_k at lb, free, at ub.
    bool subproblem(const std::vector<double> &V, const double *G, const double *z0, const double *r0, double *z) const {
        const int D = K + KB;
        std::vector<double> A(size_t(D) * D), rh(D);
        std::vector<int> st(KB);
        for (int k = 0; k < KB; ++k) st[k] = r0[k] <= lb[k] ? -1 : (r0[k] >= ub[k] ? 1 : 0);
        if (z0[0] == 0 && lb[0] < ub[0]) st[0] = 0;
        bool pos = z0[KB] > 0 || G[KB] > g;
        for (int it = 0; it < 80; ++it) {
            std::fill(A.begin(), A.end(), 0.0);
            auto at = [&](int i, int j) -> double & { return A[size_t(i) * D + j]; };
            for (int i = 0; i < K; ++i) {
                rh[i] = G[i];
                for (int j = 0; j < K; ++j) { at(i, j) = V[i * K + j]; rh[i] += V[i * K + j] * z0[j]; }
                if (i < KB) at(i, K + i) = 1;
            }
            rh[KB] -= g;
            if (!pos) { for (int j = 0; j < K; ++j) at(KB, j) = 0; at(KB, KB) = 1; rh[KB] = 0; }
            for (int k = 0; k < KB; ++k) {
                if (st[k]) { at(K + k, K + k) = 1; rh[K + k] = st[k] > 0 ? ub[k] : lb[k]; continue; }
                at(K + k, k) = 1; rh[K + k] = 0;
                for (int l = 0; l < KB; ++l) at(K + k, K + l) = -Q[k * KB + l];
            }
            if (!lu_solve(A, rh, D)) return false;
            const double *r = rh.data() + K;
            int changes = 0;
            const bool one = it > 30;  // change a single index at a time if the sets keep moving
            for (int k = 0; k < KB && !(one && changes); ++k) {
                double m = rh[k];
                for (int l = 0; l < KB; ++l) m -= Q[k * KB + l] * r[l];
                const double er = 1e-13 * (1 + std::fabs(r[k])), em = 1e-14 * (1e-3 + std::fabs(rh[k]));
                int s = st[k];
                if (s == 0) s = r[k] > ub[k] + er ? 1 : (r[k] < lb[k] - er ? -1 : 0);
                else if (lb[k] < ub[k] && s * m < -em) s = 0;
                if (s != st[k]) { st[k] = s; ++changes; }
            }
            if (!(one && changes)) {
                if (pos && rh[KB] < 0) { pos = false; ++changes; }
                else if (!pos) {
                    double t = G[KB] - g;
                    for (int j = 0; j < K; ++j) t -= V[KB * K + j] * (rh[j] - z0[j]);
                    if (t > 1e-13 * g) { pos = true; ++changes; }
                }
            }
            if (!changes) break;
        }
        std::copy(rh.begin(), rh.begin() + K, z);
        z[KB] = std::max(z[KB], 0.0);
        for (int i = 0; i < K; ++i) if (!std::isfinite(z[i])) return false;
        return true;
    }

    static bool lu_solve(std::vector<double> &A, std::vector<double> &b, int D) {
        for (int c = 0; c < D; ++c) {
            int p = c;
            for (int i = c + 1; i < D; ++i) if (std::fabs(A[i * D + c]) > std::fabs(A[p * D + c])) p = i;
            if (!(std::fabs(A[p * D + c]) > 1e-300)) return false;
            if (p != c) { std::swap_ranges(&A[p * D + c], &A[p * D] + D, &A[c * D + c]); std::swap(b[p], b[c]); }
            const double inv = 1 / A[c * D + c];
            for (int i = c + 1; i < D; ++i) {
                const double f = A[i * D + c] * inv;
                if (f == 0) continue;
                for (int j = c + 1; j < D; ++j) A[i * D + j] -= f * A[c * D + j];
                b[i] -= f * b[c];
            }
        }
        for (int i = D - 1; i >= 0; --i) {
            for (int j = i + 1; j < D; ++j) b[i] -= A[i * D + j] * b[j];
            b[i] /= A[i * D + i];
        }
        return true;
    }

    void hessian(std::vector<double> &V) const {
        std::fill(V.begin(), V.end(), 0.0);
        std::vector<double> c(K);
        for (int i = 0; i < n; ++i) {
            if (h[i] == 0) continue;
            for (int k = 0; k < KB; ++k) c[k] = B[size_t(k) * ld + i];
            c[KB] = w[i] > 0 ? 1.0 : -1.0;
            for (int k = 0; k < K; ++k)
                for (int l = 0; l <= k; ++l) V[k * K + l] += h[i] * c[k] * c[l];
        }
        for (int k = 0; k < K; ++k)
            for (int l = 0; l < k; ++l) V[l * K + k] = V[k * K + l];
    }

    // Objective and violation of the current w, and a lower bound on the optimal value that holds
    // even if w minimizes the Lagrangian only approximately: each stock's term phi satisfies
    // phi(u) >= phi(w) + e (u - w) + H/2 (u - w)^2 >= phi(w) - e^2 / (2 H) for any subgradient e at w.
    void check(const double *z, double &pobj, double &dobj, double &viol) const {
        std::vector<double> e(KB, 0.0), r(KB, 0.0);
        const double th = z[KB];
        double f = 0, L = 0, l1 = 0;
        for (int i = 0; i < n; ++i) {
            const double wi = w[i], d = dx[i], ad = std::fabs(d), aw = std::fabs(wi), at = std::fabs(wi - w0[i]);
            const double pd = wi == 0 ? pw0[i] : (ad == 0 ? 0.0 : power(ad));
            const double pt = at == ad ? pd : power(at);  // at: the trade that w really makes
            double yb = 0;
            for (int k = 0; k < KB; ++k) {
                const double bi = B[size_t(k) * ld + i];
                yb += z[k] * bi;
                e[k] += bi * wi;
            }
            const double hold = (0.5 * H[i] * wi - a[i]) * wi;
            double c = H[i] * wi - a[i] + yb, rad = 0;  // subdifferential [c - rad, c + rad]
            if (d != 0) c += std::copysign(sp[i] + cb[i] * pd, d); else rad += sp[i];
            if (wi != 0) c += std::copysign(th, wi); else rad += th;
            const double res = std::max(0.0, std::fabs(c) - rad);
            f += hold + at * (sp[i] + P.impact[i] * pt);
            L += hold + ad * (sp[i] + P.impact[i] * pd) + yb * wi + th * aw - 0.5 * res * res / H[i];
            l1 += aw;
        }
        dobj = L + risk_part(z, r.data()) - th * g;
        viol = std::max(0.0, l1 - g);
        for (int k = 0; k < KB; ++k) {
            viol = std::max({viol, P.lb[k] - e[k], e[k] - P.ub[k]});
            for (int l = 0; l < KB; ++l) f += 0.5 * e[k] * Q[k * KB + l] * e[l];
        }
        pobj = f;
    }

    bool solve(const aps_options &O, std::vector<double> &z, bool warm, aps_result *res);
};

// Starts from z if `warm`. On success z and w hold the solution.
bool Dual::solve(const aps_options &O, std::vector<double> &z, bool warm, aps_result *res) {
    std::vector<double> zn(K), zt(K), s(K), st(K), r(KB, 0.0), rt(KB), V(size_t(K) * K);
    double bmax = g;
    for (int k = 0; k < KB; ++k)
        for (double x : {P.lb[k], P.ub[k]}) if (std::isfinite(x)) bmax = std::max(bmax, std::fabs(x));
    if (!warm) {  // y = 0 and theta such that |w|_1 is close to the gross bound
        std::fill(z.begin(), z.end(), 0.0);
        double lo = 0, hi = 0;
        for (int i = 0; i < n; ++i) hi = std::max(hi, std::fabs(a[i]));
        for (int k = 0; k < 8; ++k) {
            z[KB] = 0.5 * (lo + hi);
            primal(z.data(), s.data());
            (s[KB] > g ? lo : hi) = z[KB];
        }
    }
    double D = value(z.data(), s.data(), r.data());
    if (!std::isfinite(D)) return false;
    for (int it = 0, evals = 1; it <= O.max_iter && evals < MAX_EVAL; ++it) {
        // The gradient of the dual function is the primal residual; look closer when it is small.
        double scale = std::max(0.0, s[KB] - g);
        for (int k = 0; k < KB; ++k) scale = std::max({scale, lb[k] - s[k], s[k] - ub[k]});
        if (scale < 1e-4 * bmax || O.verbose) {
            double pobj, dobj, viol;
            check(z.data(), pobj, dobj, viol);
            const double gap = std::fabs(pobj - dobj);
            scale = viol + gap;
            if (O.verbose)
                std::printf("dual %3d %15.9e %15.9e viol %8.1e theta %9.3e active %d evals %d\n", it, pobj, dobj, viol, z[KB],
                            int(n - std::count(h, h + n, 0.0)), evals);
            // Tighter than required for feasibility, since here it costs at most one more step.
            if (viol <= 0.1 * O.tol_feas * (1 + bmax) && gap <= O.tol_gap * std::max(1.0, std::min(std::fabs(pobj), std::fabs(dobj)))) {
                res->status = APS_OPTIMAL; res->iterations = it; res->method = APS_DUAL_NEWTON;
                res->pobj = pobj; res->dobj = dobj; res->viol = viol;
                return true;
            }
        }
        hessian(V);
        double tr = 0;
        for (int k = 0; k < K; ++k) tr += V[k * K + k];
        const double reg = tr * (1e-2 * std::min(1.0, scale) + 1e-12) + 1e-12;
        for (int k = 0; k < K; ++k) V[k * K + k] += reg;
        if (!subproblem(V, s.data(), z.data(), r.data(), zn.data())) return false;
        for (double t = 1;; t *= 0.5) {
            for (int k = 0; k < K; ++k) zt[k] = t == 1 ? zn[k] : z[k] + t * (zn[k] - z[k]);
            rt = r;
            const double Dt = value(zt.data(), st.data(), rt.data());
            ++evals;
            if (Dt >= D - 1e-15 * (1 + std::fabs(D))) { D = Dt; break; }
            if (t < 1e-6 || evals >= MAX_EVAL) return false;
        }
        z = zt; s = st; r = rt;
    }
    return false;
}

}  // namespace

bool dual_solve(const aps_problem &P, const aps_options &O, double *dual, double *w, aps_result *res) {
    if (P.T != 1 || P.w_target || !(P.kappa > 0)) return false;
    Dual S(P);
    if (!S.setup()) return false;
    std::vector<double> z(S.K, 0.0);
    bool warm = false;
    if (dual) {
        for (int k = 0; k < S.K; ++k) { z[k] = dual[k]; warm = warm || z[k] != 0; }
        z[S.KB] = std::max(z[S.KB], 0.0);
    }
    if (!(warm && S.solve(O, z, true, res)) && !S.solve(O, z, false, res)) return false;
    for (int i = 0; i < S.n; ++i) w[i] = S.sg[i] * S.w[i];
    if (dual) std::copy(z.begin(), z.end(), dual);
    return true;
}
