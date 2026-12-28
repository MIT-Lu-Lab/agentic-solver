# Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The row functions of the structured form and their exact proximal operators, on the GPU.

  PWQ       a separable convex piecewise-quadratic function per row, within bounds
  Budget    groups {r <= cap, sum vol (r - t)_+ <= L} (convex dose-volume constraints)
  MaxGroup  groups c max(0, max_i s_i (r_i - b_i)) (maximum-dose type goals)
"""
import cupy as cp
import cupyx.scipy.sparse as csp
import numpy as np

_PROX = cp.RawKernel(r'''
extern "C" __global__ void pwq_prox(const int n, const int K, const double* v, const double* sig, const double* B,
                                    const double* G, const double* S, const double* lo, const double* hi, double* r) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double s = sig[i], sv = s * v[i];
    const double* b = B + (long long)i * K;
    const double* g = G + (long long)i * (K + 1);
    const double* sl = S + (long long)i * (K + 1);
    double x = (sv - g[0]) / (sl[0] + s);
    for (int k = 0; k < K; ++k) {
        if (x < b[k]) break;
        x = (sv - g[k + 1]) / (sl[k + 1] + s);
        if (x < b[k]) { x = b[k]; break; }
    }
    r[i] = fmin(fmax(x, lo[i]), hi[i]);
}''', 'pwq_prox')


# the breakpoints of row i (sorted) and the slope tables: G0 and S0 plus the running sums of the jumps at the breakpoints
_TABLES = cp.RawKernel(r'''
extern "C" __global__ void pwq_tables(const int n, const int K, const long long* ptr, const double* t, const double* dG, const double* dS,
                                      const double* G0, const double* S0, double* B, double* G, double* S) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double *b = B + (long long)i * K, *g = G + (long long)i * (K + 1), *s = S + (long long)i * (K + 1);
    long long p = ptr[i], m = ptr[i + 1] - p;
    double cg = 0.0, cs = 0.0;
    g[0] = G0[i]; s[0] = fmax(S0[i], 0.0);
    for (int k = 0; k < K; ++k) {
        b[k] = k < m ? t[p + k] : __longlong_as_double(0x7ff0000000000000LL);
        if (k < m) { cg += dG[p + k]; cs += dS[p + k]; }
        g[k + 1] = G0[i] + cg; s[k + 1] = fmax(S0[i] + cs, 0.0);
    }
}''', 'pwq_tables')


_SEGMAX = cp.RawKernel(r'''
extern "C" __global__ void seg_max(const int ng, const long long* ptr, const double* v, const double init, double* out) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= ng) return;
    double m = init;
    for (long long k = ptr[g]; k < ptr[g + 1]; ++k) m = fmax(m, v[k]);
    out[g] = m;
}''', 'seg_max')


def seg_max(ptr, v, init):
    """maximum of v over each contiguous segment, and init; exact in double (cupyx.scatter_max of CuPy 14.3 rounds to float32)"""
    ng = int(ptr.size) - 1
    out = cp.empty(ng)
    _SEGMAX(((ng + 255) // 256,), (256,), (np.int32(ng), ptr, cp.ascontiguousarray(v, dtype=cp.float64), np.float64(init), out))
    return out


_MAXG = cp.ElementwiseKernel('float64 e, float64 wt, float64 th', 'float64 a, float64 b',
                             'double ex = e - th; a = ex > 0.0 ? wt * ex : 0.0; b = ex > 0.0 ? wt : 0.0;', 'maxg_terms')
_BUDG = cp.ElementwiseKernel('float64 v, float64 lam, float64 vol, float64 t, float64 cap', 'float64 z, float64 a, float64 b',
                             '''double w = v - lam * vol;
                             z = fmin(cap, v > t ? fmax(t, w) : v);
                             a = vol * fmax(z - t, 0.0);
                             b = (v > t && w > t && w < cap) ? vol * vol : 0.0;''', 'budget_terms')


class PWQ:
    """phi_i(r) = I_[lo,hi] + sum of hinges a (s (r - t))_+ + b (s (r - t))_+^2, s = +1 (upper) or -1 (lower).

    The derivative is piecewise linear: G[i,k] + S[i,k] r on the k-th segment between the sorted breakpoints B[i,:]."""

    def __init__(self, n, row, sgn, t, a, b, lo, hi):
        ok = np.isfinite(t) & ((a > 0) | (b > 0))
        row, sgn, t, a, b = row[ok], sgn[ok], t[ok], a[ok], b[ok]
        self.n = n
        self.hinges = tuple(cp.asarray(x) for x in (row, sgn, t, a, b))
        low = sgn < 0
        G0 = -np.bincount(row[low], weights=(a + 2 * b * t)[low], minlength=n)
        S0 = np.bincount(row[low], weights=2 * b[low], minlength=n)
        dG = np.where(low, a + 2 * b * t, a - 2 * b * t)
        dS = np.where(low, -2 * b, 2 * b)
        o = np.lexsort((t, row))
        row, t, dG, dS = row[o], t[o], dG[o], dS[o]
        cnt = np.bincount(row, minlength=n)
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        K = self.K = max(1, int(cnt.max()) if len(row) else 1)
        self.B, self.G, self.S = cp.empty((n, K)), cp.empty((n, K + 1)), cp.empty((n, K + 1))
        if n:
            _TABLES(((n + 255) // 256,), (256,), (np.int32(n), np.int32(K), *(cp.asarray(a) for a in (np.append(start, len(row)).astype(np.int64), t, dG, dS, G0, S0)),
                                                  self.B, self.G, self.S))
        self.lo, self.hi = cp.asarray(lo), cp.asarray(hi)

    def prox(self, v, sig):
        """argmin phi(r) + sig/2 (r - v)^2"""
        r = cp.empty(self.n)
        if self.n:
            _PROX(((self.n + 255) // 256,), (256,), (np.int32(self.n), np.int32(self.K), v, sig, self.B, self.G, self.S, self.lo, self.hi, r))
        return r


class Budget:
    """Projection onto the budget groups {r <= cap, sum vol (r - t)_+ <= L}, all groups together, no host round trip."""

    def __init__(self, groups, offset):
        self.ng = len(groups)
        if not self.ng:
            return
        idx, gid, vol, t, cap = [], [], [], [], []
        for k, g in enumerate(groups):
            n = g['rows'].stop - g['rows'].start
            idx.append(np.arange(g['rows'].start, g['rows'].stop) + offset); gid.append(np.full(n, k))
            vol.append(np.asarray(g['vol'], float)); t.append(np.full(n, g['t'])); cap.append(np.full(n, g['cap']))
        self.idx, self.gid, self.vol, self.t, self.cap = (cp.asarray(np.concatenate(x)) for x in (idx, gid, vol, t, cap))
        self.L = cp.asarray(np.array([g['L'] for g in groups], float))
        self.ptr = cp.asarray(np.concatenate([[0], np.cumsum([len(x) for x in gid])]).astype(np.int64))
        self.lam = cp.zeros(self.ng)
        self.lam_h = np.zeros(self.ng); self.Lh = np.array([g['L'] for g in groups], float)
        n = int(self.gid.size)
        self.segm = csp.csr_matrix((cp.ones(n), (self.gid, cp.arange(n))), shape=(self.ng, n))

    def project(self, v, maxit=80):
        """Each group: z_i = min(cap, max(t, v_i - lam vol_i)) where v_i > t (z_i = min(cap, v_i) otherwise), lam >= 0 the
        root of g(lam) = sum vol (z - t)_+ = L, lam = 0 if g(0) <= L.  g is nonincreasing; safeguarded Newton from the
        multiplier of the previous call, with the bracket kept on the host (there are only a few groups)."""
        vol, t, cap, gid, L, ng = self.vol, self.t, self.cap, self.gid, self.Lh, self.ng

        def at(lam):
            z, a, b = _BUDG(v, cp.asarray(lam)[gid], vol, t, cap)
            return z, cp.asnumpy(self.segm @ a), cp.asnumpy(self.segm @ b)
        lam = self.lam_h.copy()
        lo, hi = np.zeros(ng), np.full(ng, np.inf)
        left = np.zeros(ng, bool)                  # g(lo) > L has been seen
        done = np.zeros(ng, bool)
        hi0 = None
        for _ in range(maxit):
            z, gv, sl = at(lam)
            used = lam
            over = gv > L
            lo = np.where(over & ~done, lam, lo); left |= over & ~done
            hi = np.where(~over & ~done, np.minimum(hi, lam), hi)
            done |= (abs(gv - L) <= 1e-12 * L) | ((lam == 0.0) & ~over) | (left & np.isfinite(hi) & (hi - lo <= 1e-15 * hi))
            if done.all():
                break
            ln = lam + (gv - L) / np.where(sl > 0.0, sl, 1.0)
            bad = (sl <= 0.0) | ~(ln > lo) | ~(ln < hi)
            if (bad & ~done & ~np.isfinite(hi)).any():
                if hi0 is None:                    # g vanishes there
                    hi0 = cp.asnumpy(seg_max(self.ptr, (v - t) / vol, 0.0))
                hi = np.where(np.isfinite(hi), hi, hi0)
            lam = np.where(done, lam, np.where(bad, np.where(left, 0.5 * (lo + hi), 0.0), ln))
        self.lam_h = used; self.lam = cp.asarray(used)
        return z


class MaxGroup:
    """Groups of rows that shared one cost-carrying slack: f(r) = c max(0, max_i s_i (r_i - b_i)), with its exact prox."""

    def __init__(self, groups):
        self.ng = len(groups)
        if not self.ng:
            return
        gid = np.concatenate([np.full(len(g['idx']), k) for k, g in enumerate(groups)])
        self.ptr = cp.asarray(np.concatenate([[0], np.cumsum([len(g['idx']) for g in groups])]).astype(np.int64))
        self.idx, self.gid, self.s, self.b = (cp.asarray(x) for x in (np.concatenate([g['idx'] for g in groups]), gid,
                                                                      np.concatenate([g['s'] for g in groups]), np.concatenate([g['b'] for g in groups])))
        self.c = cp.asarray(np.array([g['c'] for g in groups], float))
        self.var = np.array([g['j'] for g in groups])
        n = int(self.gid.size)
        self.segm = csp.csr_matrix((cp.ones(n), (self.gid, cp.arange(n))), shape=(self.ng, n))
        self.th = None

    def excess(self, r):
        """the slack value max(0, max_i s_i (r_i - b_i)) of every group"""
        return seg_max(self.ptr, self.s * (r - self.b), 0.0)

    def prox(self, w, sig, maxit=60):
        """argmin f(r) + sum_i sig_i / 2 (r_i - w_i)^2:  r_i = w_i - (e_i - th)_+ / s_i with e = s (w - b) and th >= 0 the
        root of h(th) = sum_i wt_i (e_i - th)_+ = c (th = 0 if h(0) <= c).  h is convex, decreasing and piecewise linear,
        so Newton's iteration from any point is on the left of the root after one step and ends in finitely many; it
        starts from the root of the previous call."""
        e = self.s * (w - self.b)
        wt = sig / (self.s * self.s)
        th = self.th if self.th is not None else cp.zeros(self.ng)
        c = self.c
        for _ in range(maxit):
            a, b_ = _MAXG(e, wt, th[self.gid])
            hv = self.segm @ a; sl = self.segm @ b_
            tn = cp.where(sl > 0.0, cp.maximum(th + (hv - c) / cp.maximum(sl, 1e-300), 0.0), 0.0)
            # at the root to working precision: the residual is within rounding, or the Newton step no longer moves th
            if bool(((abs(hv - c) <= 1e-12 * c) | ((th == 0.0) & (hv <= c)) | (abs(tn - th) <= 4e-16 * abs(th))).all()):
                break
            th = tn
        self.th = th
        return w - cp.maximum(e - th[self.gid], 0.0) / self.s


_CURV = cp.RawKernel(r'''
extern "C" __global__ void pwq_curv(const int n, const int K, const double* v, const double* sig, const double* B,
                                    const double* G, const double* S, const double* lo, const double* hi, double* curv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double s = sig[i], sv = s * v[i];
    const double* b = B + (long long)i * K;
    const double* g = G + (long long)i * (K + 1);
    const double* sl = S + (long long)i * (K + 1);
    double x = (sv - g[0]) / (sl[0] + s);
    int seg = 0, kink = 0;
    for (int k = 0; k < K; ++k) {
        if (x < b[k]) break;
        x = (sv - g[k + 1]) / (sl[k + 1] + s);
        seg = k + 1;
        if (x < b[k]) { kink = 1; break; }
    }
    if (x <= lo[i] || x >= hi[i]) kink = 1;
    curv[i] = kink ? -1.0 : sl[seg];
}''', 'pwq_curv')


def curvature(f, v, sig, out=None):
    """second derivative of the row function at its prox point (the same walk as PWQ.prox); -1 at a kink or a bound"""
    if out is None:
        out = cp.empty(f.n)
    if f.n:
        _CURV(((f.n + 255) // 256,), (256,), (np.int32(f.n), np.int32(f.K), cp.ascontiguousarray(v), cp.ascontiguousarray(sig), f.B, f.G, f.S, f.lo, f.hi, out))
    return out
