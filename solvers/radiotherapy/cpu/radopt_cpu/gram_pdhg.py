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

"""PDHG in the metric of the Gram matrix of the structured operator, on the CPU.

  min_u 1/2 u'Hu + c'u + f(K u)          f = sum of the row functions (voxel functions, machine rows, groups) and of the
                                         indicators of the bounds of u, which are rows of K here (identity rows)

A step with positive row weights s (Sigma = diag(s)) is

  ubar = u - S^-1 (H u + c + K'y),   S = H + K' Sigma K,
  w    = y + Sigma K (2 ubar - u),   z = prox_f at w / Sigma,   ybar = w - Sigma z,

i.e. PDHG with the primal metric K' Sigma K (equivalently Douglas-Rachford splitting in the metric Sigma).  S is a dense
q x q matrix (q is a few thousand), refactorized when the weights change, which they do only at restarts.  The points are
combined by over-relaxation (rho = 1.6) and Anderson acceleration.  The iteration runs in native/core.c, ten steps at a time.

Row weights.  A row on a linear piece of its function gets a small weight, a row on a quadratic piece the curvature of the
piece, a row at a kink or an active bound a large one; a row that moved between two restarts gets the secant slope of its
function between the two points, |dy| / |db|.  All weights are relative to a scale omega that balances the primal and the
dual movement.

Near the end, if the library's residuals stall at the rounding floor although the solver's own ones are below the tolerance,
the equality-constrained QP of the current pieces is solved in one factorization (polish).
"""
import time

import numpy as np
import scipy.sparse as sp

from .gram import Cholesky, Remainder, VoxelGram
from .native import lib, ptr, view
from .split import Split
from .verify import Gate

CHECK = 10                   # iterations between two checks
RHO = 1.6                    # over-relaxation
W_LO, W_HI = 1e-2, 1e3       # weights of the linear pieces and of the kinks relative to omega
W_MAX = 1e6                  # a larger class weight costs digits in the dual update
FLIP = 0.7                   # damping of the weight of a row per change of its class
SECANT = 0.7                 # geometric share of the secant weight
LAZY = 1.2                   # a row's weight in S is updated when its logarithm has moved by this much
BUDGET_TOL = 1e-2            # own residual from which the rows of budget groups get weights of their own
REFACTOR = 0.05              # refactorize when some log weight has moved by more than this


def scaling(A, T, spans):
    """Dr, Dc of the scaled operator Dr K Dc: square roots of the row and column sums of |K|, Dr uniform within every span of rows (the
    budget groups)"""
    r, c = np.empty(T.shape[0]), np.empty(A.shape[1])
    lib().ra_abs_sums(*A.shape, *A.args(), T.shape[0], *T.args(), ptr(r), ptr(c))
    Dr, Dc = (1.0 / np.where(x > 0, np.sqrt(x), 1.0) for x in (r, c))
    for a, b in spans:
        Dr[a:b] = np.exp(np.log(Dr[a:b]).mean())
    return Dr, Dc


def _prepare(inst):
    """the scaled operator and Hessian of the model"""
    P = inst.model
    spans = list(zip((P['budget']['start'] + P['nv']).tolist(), (P['budget']['stop'] + P['nv']).tolist()))

    def operator():
        A, T, nr = P['A'], P['T'], P['A'].shape[0]
        Dr, Dc = scaling(A, T, spans)
        As, Ts = A.scaled(None, Dc), T.scaled(Dr, np.concatenate([np.ones(nr), Dc]))
        return Dr, Dc, As, Ts
    Dr, Dc, A, T = inst.memo('gram operator', (P['A'], P['T'], spans), operator)
    H = inst.memo('gram H', (P['H'], Dc), lambda: P['H'].scaled(Dc, Dc))
    return P, Dr, Dc, A, T, H


class GramPDHG(Split):
    """One solve.  In scaled variables u~ = u / Dc, y~ = y / Dr, K~ = Dr K Dc; here u, y, v (= K u) are the scaled ones and
    `original` (split.py) maps a point back."""

    def __init__(self, inst, tol, verbose=False):
        t0 = time.perf_counter()
        self.inst, self.tol, self.verbose = inst, tol, verbose
        self.P, self.Dr, self.Dc, self.A, self.T, self.Hs = P, Dr, Dc, A, T, H = _prepare(inst)
        self.q, self.nv, self.no, self.nb = P['q'], P['nv'], P['no'], P['nb']
        q, m = self.q, T.shape[0]
        self.m, self.bcol, self.Dr2 = m, P['bcol'], Dr * Dr
        self.c0, self.c, self.cnorm = P['c'], P['c'] * Dc, float(np.abs(P['c']).max())
        self.checker = inst.checker
        memo = inst.memo
        self.voxels = memo('gram clusters', (A,), lambda: VoxelGram(A))
        self.rest = memo('gram remainder', (A, T), lambda: Remainder(A, T.scipy()))
        self.Hd = memo('gram dense H', (H,), self._dense_H)
        self.part, self.S = None, np.empty((q, q), np.float32)
        nr = np.diff(A.p).astype(float)
        self.memory = 30 if (nr ** 2).sum() / 2 / (2 * A.nnz + q * q) > 80.0 else 10
        self.native(A, T, H, P['f'], self.memory, RHO)
        if 12.0 * H.nnz > 5.0 * q * q:                      # half of the dense matrix is less to read than the sparse one
            lib().ra_loop_dense(self.h, ptr(self.Hd))
        self.count = dict(factorizations=0, restarts=0, polish=0, double=0)
        self.hinges = [np.ascontiguousarray(a) for a in P['f']['hinges']]
        self.in_budget = np.zeros(m, np.int8)
        self.in_budget[self.bud.idx] = 1
        gdiag = memo('gram diagonal', (A, T), lambda: self._column_squares())
        hdiag = self.Hd[np.arange(q), np.arange(q)]
        ok = (gdiag > 0) & (hdiag > 0)
        # omega starts from the scale of the quadratic term against K'K (geometric mean of the diagonal ratios)
        self.omega = float(np.exp(np.log(hdiag[ok] / gdiag[ok]).mean())) if ok.any() else 1.0
        self.chol = Cholesky(q)
        self.w = dict(cls=np.zeros(m, np.int8), seen=np.full(m, -1, np.int8), nflip=np.zeros(m), curv=np.ones(m), init=True,
                      override=np.full(m, -1, np.int8), prop=np.ones(m, np.int8), budget=False, last=None)
        self.setup_time = time.perf_counter() - t0

    def _dense_H(self):
        D = np.empty((self.q, self.q))
        lib().ra_to_dense(self.q, *self.Hs.args(), ptr(D))
        return D

    def _column_squares(self):
        """diag(K'K)"""
        one = np.ones(self.m)
        d = self.A.tdot(self.rest.by_voxel(one), squares=True)
        r = self.rest
        on = r.pair_at // self.q == r.pair_at % self.q
        d[r.pair_at[on] % self.q] += (r.pairs @ one)[on]
        if r.cross is not None:
            Y = (r.cross @ one).reshape(len(r.cols), r.nr)
            At = self.A.transpose()[0]
            for c, y in zip(r.cols, Y):
                d[c] += 2.0 * float(At.v[At.p[c]:At.p[c + 1]] @ y[At.i[At.p[c]:At.p[c + 1]]])
        return d

    def vector(self, k):
        """a vector of the native iteration: 0 u, 1 y, 2 v (the point), 3 ut, 4 yt, 5 vt, 6 w, 7 z (the last step)"""
        return view(lib().ra_loop_vector(self.h, k), self.q if k in (0, 3) else self.m)

    # ---- the metric ----
    def metric(self, w):
        """H + K' diag(w) K, lower triangle by columns, in a new array"""
        S = np.zeros((self.q, self.q))
        self.voxels.add(self.rest.by_voxel(w), S)
        self.rest.add(w, S)
        S += self.Hd
        return S

    def factor(self, wt, om, prop):
        """S = H + K' diag(w) K factorized for weights w close to wt (LAZY); returns w.  The Gram matrix of A is kept in two
        parts, G_fix + om G_prop (in G_prop the rows whose weight is a fixed multiple of omega), so a change of omega costs
        no Gram matrix and a restart only the voxels whose weight changed."""
        self.count['factorizations'] += 1
        L, q, m, by_voxel = lib(), self.q, self.m, self.rest.by_voxel
        wt, prop, g = np.ascontiguousarray(wt), np.ascontiguousarray(prop, np.int8), self.part
        fresh = g is None
        if fresh:
            g = self.part = dict(a=np.empty(m), b=np.empty(m), Gf=np.empty((q, q)), Gp=np.empty((q, q)))
        s = np.empty(m)
        L.ra_split_weights(m, ptr(wt), ptr(prop), om, LAZY, int(fresh), ptr(g['a']), ptr(g['b']), ptr(s))
        v = by_voxel(g['a']), by_voxel(g['b'])
        if not fresh:
            d = np.empty(len(v[0])), np.empty(len(v[0]))
            changed = [L.ra_change(len(d[k]), ptr(v[k]), ptr(g['v'][k]), ptr(d[k])) for k in (0, 1)]
            fresh = max(changed) > 0.5 * len(d[0])
        for k, G in enumerate((g['Gf'], g['Gp'])):
            if fresh:
                L.ra_zero(q * q, ptr(G))
            if fresh or changed[k]:
                self.voxels.add(v[k] if fresh else d[k], G)
        if fresh:
            g['v'] = v
        L.ra_assemble(q, ptr(self.Hd), ptr(g['Gf']), ptr(g['Gp']), om, ptr(self.S))
        self.rest.add(s, self.S)
        if self.chol.factor(self.S):                        # single precision was not enough
            self.count['double'] += 1
            if self.chol.factor(self.metric(s)):
                raise np.linalg.LinAlgError('the matrix of the metric is not positive definite')
        self.s = s
        L.ra_loop_weights(self.h, ptr(s), self.chol.h, om)
        return s

    # ---- row weights ----
    def class_weights(self, w, s):
        """the weights of the classes at the prox point of w (the argument of the last dual step, weights s)"""
        st, om, m, bud, mxg, spn, f = self.w, self.omega, self.m, self.bud, self.mxg, self.spn, self.tables
        arg, sg = w / (s * self.Dr), s * self.Dr2
        cv = np.empty(m)
        lib().ra_prox(m, *(ptr(a) for a in f[3:9]), ptr(arg), ptr(sg), None, ptr(cv))
        ovr, z = st['override'], self.vector(7)
        if bud.ng and st['budget']:            # a row of a budget group: at a kink when the projection clamps it
            zb, vb = z[bud.idx], arg[bud.idx]
            ovr[bud.idx] = np.where((zb >= bud.cap) | ((vb > bud.t) & (zb <= bud.t)), 2, 0)
        if mxg.ng:                             # a row of a max-type group: an equation when it carries a multiplier
            ovr[mxg.idx] = np.where(np.abs(arg[mxg.idx] - z[mxg.idx]) > 0, 2, 0)
        if spn.ng:                             # the same for a span; its limit is one while the multiplier is below the weight
            ovr[spn.idx] = np.where(np.abs(arg[spn.idx] - z[spn.idx]) > 0, 2, 0)
            ovr[spn.idx[spn.last]] = np.where((self.wd_step > 0) & (self.wd_step < spn.c), 2, 0)
        new, prop = np.empty(m), np.empty(m, np.int8)
        lib().ra_class_weights(m, ptr(cv), ptr(ovr), ptr(self.Dr2), om, int(st['init']), np.log(W_LO), np.log(W_HI), FLIP, W_MAX,
                               ptr(st['seen']), ptr(st['cls']), ptr(st['nflip']), ptr(st['curv']), ptr(new), ptr(prop))
        st['init'] = False
        if bud.ng and not st['budget']:
            new[bud.idx] = om; prop[bud.idx] = 1
        st['prop'] = prop
        return new

    def new_weights(self, y, s):
        """class weights, replaced by secant weights where a row has moved between pieces since the last restart"""
        st, om = self.w, self.omega
        new = self.class_weights(self.vector(6), s)
        first = st['last'] is None
        if first:
            st['last'] = np.empty(self.m), np.empty(self.m), np.empty(self.m, np.int8)
        lib().ra_secant(self.m, ptr(self.vector(7)), ptr(self.Dr), ptr(y), ptr(st['seen']), ptr(s), ptr(self.in_budget), om, W_LO, W_HI, SECANT, int(first),
                        *(ptr(a) for a in st['last']), ptr(new), ptr(st['prop']))
        return new

    # ---- points ----
    def own_residuals(self, u, y, v):
        """primal, dual and gap residual of the split form"""
        L, m, w, yt, out = lib(), self.m, np.empty(self.m), np.empty(self.m), np.empty(3)
        L.ra_argument(m, ptr(v), ptr(y), ptr(self.Dr), ptr(w))
        z = self.prox(w)
        L.ra_split_point(m, ptr(v), ptr(w), ptr(z), ptr(self.Dr), ptr(yt), ptr(out))
        Hu, Kty = self.H(u) / self.Dc, self.Kt(yt) / self.Dc
        x = u * self.Dc
        amax = lambda a: float(np.abs(a).max())
        rp = float(out[0] / (1.0 + out[1]))
        rd = amax(Hu + self.c0 + Kty) / (1.0 + max(self.cnorm, amax(Hu), amax(Kty)))
        h = self.hinges
        fz = L.ra_hinges(len(h[0]), *(ptr(a) for a in h), ptr(z)) + self.P['const']
        if self.mxg.ng:
            fz += float(self.mxg.c @ self.mxg.excess(z[self.mxg.idx]))
        if self.spn.ng:
            fz += float(self.spn.c @ self.spn.excess(z[self.spn.idx]))
        quad = 0.5 * float(x @ Hu)
        pobj, dobj = quad + float(self.c0 @ x) + fz, -quad + fz - float(out[2])
        return (rp, rd, abs(pobj - dobj) / (1.0 + max(abs(pobj), abs(dobj)))), pobj

    # ---- polish ----
    def _budget_classes(self, z, w):
        """rows of the budget groups at their cap, clamped (at the cap or the threshold), and above the threshold in an
        active group"""
        b = self.bud
        zb, wb = z[b.idx], w[b.idx]
        eps = 1e-12 * (1.0 + abs(zb))
        atcap = zb >= b.cap - eps
        clamped = atcap | ((wb > b.t) & (zb <= b.t + eps))
        return atcap, clamped, (wb > b.t) & ~clamped & (b.lam[b.gid] > 0)

    def _span_classes(self, z, w):
        """rows of the spans at the upper level, at the lower level, and the limits that hold (their multiplier is between 0 and the weight)"""
        g = self.spn
        d, limit = g.s * (w - z)[g.idx], np.zeros(len(g.idx), bool)
        limit[g.last] = True
        return (d > 0) & ~limit, (d < 0) & ~limit, limit & ((g.th > 0) & (g.th < g.c))[g.gid]

    def class_code(self, y, v):
        """the piece of every row at the prox point (0 smooth, 1 pinned, 2 above the threshold of an active budget group, 3
        at the excess of a max-type group or the upper level of a span, 4 at its lower level): what a polish depends on"""
        w = v / self.Dr + y * self.Dr
        z, curv = self.prox(w, True)
        code = (curv < 0.0).astype(np.int8)
        if self.bud.ng:
            _, clamped, above = self._budget_classes(z, w)
            code[self.bud.idx] = np.where(clamped, 1, np.where(above, 2, 0)).astype(np.int8)
        g = self.mxg
        if g.ng:
            on = g.s * (w[g.idx] - g.b) > g.th[g.gid]
            code[g.idx] = np.where(on, np.where(g.th[g.gid] > 0, 3, 1), 0).astype(np.int8)
        g = self.spn
        if g.ng:
            up, dn, limit = self._span_classes(z, w)
            code[g.idx] = np.where(up, 3, np.where(dn, 4, np.where(limit, 1, 0))).astype(np.int8)
            code[g.idx[g.last]] += 2 * (g.th == g.c).astype(np.int8)
        return code

    def rows(self, idx):
        """the rows idx of the scaled K"""
        T, nr = self.T.scipy()[idx], self.A.shape[0]
        V, U = T[:, :nr].tocsc(), T[:, nr:]
        used = np.flatnonzero(np.diff(V.indptr))
        return V[:, used] @ self.A.select(rows=used).scipy() + U

    def polish(self, u, y, v):
        """the solution of the equality-constrained QP of the pieces at the prox point of (u, y, v), as a point (u, y, v),
        and the number of rows whose multiplier then leaves its piece (-1: the pieces are inconsistent)"""
        m, q, nv, no, nb = self.m, self.q, self.nv, self.no, self.nb
        Dr, Dc, Dr2, bud, mxg, spn = self.Dr, self.Dc, self.Dr2, self.bud, self.mxg, self.spn
        w = v / Dr + y * Dr
        z, curv = self.prox(w, True)
        yh = w - z
        pin = curv < 0.0                                    # rows held at a kink or bound; the others are S r + G
        S = np.where(pin, 0.0, curv)
        G = np.where(pin, 0.0, yh - S * z)
        groups = []                                         # active budget groups: (group, rows, volumes, right-hand side)
        if bud.ng:
            atcap, clamped, above = self._budget_classes(z, w)
            pin[bud.idx] = clamped; S[bud.idx] = 0.0; G[bud.idx] = 0.0
            lam, gid, ab, cap, vol, t, capv, idx = bud.lam, bud.gid, above, atcap, bud.vol, bud.t, bud.cap, bud.idx
            for k in range(bud.ng):
                sel = (gid == k) & ab
                if lam[k] > 0 and sel.any():
                    cc = (gid == k) & cap
                    d = bud.L[k] + float((vol[sel] * t[sel]).sum()) - float((vol[cc] * (capv[cc] - t[cc])).sum())
                    groups.append((k, idx[sel], vol[sel], d))
        # the rows A_idx sit at levels that are unknowns ex with the costs c_A,  r = A_b + N ex:  parts (A_idx, A_b, N, c_A, ex)
        none = np.zeros(0)
        moving = [(none.astype(int), none, sp.csr_matrix((0, 0)), none, none)]
        # rows of a max-type group with a positive excess th: those above it sit at s_i (r_i - b_i) = ex_g with cost c_g; in a group at
        # zero excess the rows at s_i (r_i - b_i) = 0 are pinned
        if mxg.ng:
            th = mxg.th
            on = mxg.s * (w[mxg.idx] - mxg.b) > th[mxg.gid]
            active = th[:mxg.ng] > 0
            act = on & active[mxg.gid]
            S[mxg.idx] = np.where(on, 0.0, S[mxg.idx]); G[mxg.idx] = np.where(on, 0.0, G[mxg.idx])
            pin[mxg.idx] = pin[mxg.idx] | (on & ~act)
            N = sp.csr_matrix((1.0 / mxg.s[act], (np.arange(act.sum()), mxg.gid[act])), shape=(int(act.sum()), mxg.ng))
            moving.append((mxg.idx[act], mxg.b[act], N[:, np.flatnonzero(active)], mxg.c[active], th[active]))
        # rows of a span with a positive multiplier th: the upper ones sit at the level hi, the lower ones at lo; the limit is hi - lo
        # when th is below the weight c, else hi has the cost c and lo the cost -c.  A level at its bound does not move.
        if spn.ng:
            hi, lo, _ = spn.levels(z[spn.idx])
            up, dn, limit = self._span_classes(z, w)
            on, full = spn.th > 0, np.where(spn.th == spn.c, spn.c, 0.0)
            if (on & (hi <= lo)).any():
                raise np.linalg.LinAlgError('all members of a span are equal')
            S[spn.idx] = 0.0; G[spn.idx] = 0.0
            G[spn.idx[spn.last]] = -full * spn.s[spn.last]
            at = np.flatnonzero(up | dn | limit)
            sgn = np.stack([up | limit, np.where(limit, -1.0, dn)])[:, at] / spn.s[at]           # r = b + sgn_0 hi + sgn_1 lo
            k, g, x = np.arange(len(at)), spn.gid[at], np.concatenate([hi, lo])
            free = np.tile(on, 2) & (abs(x - np.concatenate([spn.least, spn.most])) > 1e-12 * (1.0 + abs(x)))
            N = sp.csr_matrix((sgn.ravel(), (np.tile(k, 2), np.concatenate([g, g + spn.ng]))), shape=(len(at), 2 * spn.ng))
            moving.append((spn.idx[at], spn.b[at] + N @ np.where(free, 0.0, x), N[:, np.flatnonzero(free)], np.concatenate([full, -full])[free], x[free]))
        A_idx, A_b, c_A, ex = (np.concatenate([e[k] for e in moving]) for k in (0, 1, 3, 4))
        N = sp.block_diag([e[2] for e in moving], format='csr'); Nt = N.T.tocsr(); nA = N.shape[1]
        maxed = np.zeros(m, bool); maxed[A_idx] = True
        pinb = pin[nv + no:]
        jb = self.bcol[pinb]
        fixed = np.zeros(q, bool); fixed[jb] = True
        pinr = pin.copy(); pinr[nv + no:] = False           # the pinned rows that are equations (not bounds)
        Pr = np.where(pinr)[0]
        ng = len(groups)
        a_list = [self.Kt(np.asarray(np.bincount(i, weights=vo, minlength=m)) / Dr) for _, i, vo, _ in groups]
        d_g = np.asarray([d for _, _, _, d in groups])
        # method of multipliers on one factorization: the equations enter the matrix with a large penalty weight, and
        # the exact KKT system is solved by iterative refinement.  Unknowns: u and the excesses ex.
        pen = 1e5 * self.omega
        rho_r, rho_A = pen * Dr2[Pr], pen * Dr2[A_idx]
        rho_g = np.asarray([pen * float(Dr2[np.asarray(i)].mean()) / float((vo * vo).sum()) for _, i, vo, _ in groups])
        wS = S / Dr2
        F = np.where(~fixed)[0]; nF = len(F)
        M = self.metric(wS + np.where(pinr | maxed, pen, 0.0))              # lower triangle by columns: M[j, i], i >= j
        for k, a in enumerate(a_list):
            lib().ra_dense_rows(q, 1, ptr(a), ptr(np.array([float(rho_g[k])])), ptr(M))
        Me = np.zeros((nF + nA, nF + nA))
        Me[:nF, :nF] = M[np.ix_(F, F)]; del M                # row j of the array is column j of the matrix
        if nA:
            Me[:nF, nF:] = -(self.rows(A_idx).T @ sp.diags(rho_A / Dr[A_idx]) @ N).toarray()[F]
            Me[nF:, nF:] = (Nt @ sp.diags(rho_A) @ N).toarray()
        d = np.arange(nF + nA)
        Me[d, d] += 1e-12 * float(np.diagonal(Me).max())
        solve = Cholesky(nF + nA)
        if solve.factor(Me):
            raise np.linalg.LinAlgError('the matrix of the polish is not positive definite')
        g0 = self.c + self.Kt(G / Dr)

        def rows_t(nr, na):
            e = np.zeros(m); e[Pr] = nr; e[A_idx] = na
            return e / Dr

        def excess_t(na):
            return -(Nt @ na)

        def lhs(r, x, ex):
            return r[Pr], r[A_idx] - N @ ex, np.stack([a @ x for a in a_list]) if ng else np.zeros(0)
        amax = lambda a: float(abs(a).max()) if a.size else 0.0
        u = u.copy(); u[jb] = z[nv + no:][pinb] / Dc[jb]
        nr, na, ngv = yh[Pr].copy(), yh[A_idx].copy(), np.asarray([float(bud.lam[k]) for k, _, _, _ in groups])
        v = self.K(u)
        scale1, scale2 = 1.0 + amax(g0), 1.0 + amax(v / Dr)
        hist, stalled = [], False
        for it in range(30):
            c1, c2, c3 = lhs(v / Dr, u, ex)
            e2r, e2a, e2g = z[Pr] - c1, A_b - c2, d_g - c3
            kt = self.Kt(wS * v + rows_t(nr - rho_r * e2r, na - rho_A * e2a))
            gx, pn = np.zeros(q), self.Kt(rows_t(rho_r * e2r, rho_A * e2a))
            for k, a in enumerate(a_list):
                gx += (ngv[k] - rho_g[k] * e2g[k]) * a
                pn += (rho_g[k] * e2g[k]) * a
            rhs_u = -(g0 + self.H(u) + kt + gx); rhs_u[fixed] = 0.0
            rhs_x = -(c_A + excess_t(na - rho_A * e2a))
            # the residual of the exact system: the right-hand side without its penalty part
            e1 = rhs_u - pn; e1[fixed] = 0.0
            e1x = rhs_x - excess_t(rho_A * e2a)
            hist.append(max(amax(e1) / scale1, amax(e1x) / scale1, max(amax(e2r), amax(e2a), amax(e2g)) / scale2))
            if hist[-1] <= 1e-14:
                break
            if it >= 4 and hist[-1] > 0.3 * hist[-3]:       # no contraction: the pieces are inconsistent
                stalled = True
                break
            sol = solve(np.concatenate([rhs_u[F], rhs_x]))
            dx = np.zeros(q); dx[F] = sol[:nF]; dex = sol[nF:]
            dv = self.K(dx)
            d1, d2, d3 = lhs(dv / Dr, dx, dex)
            u += dx; ex = ex + dex; v += dv
            nr += rho_r * (d1 - e2r); na += rho_A * (d2 - e2a); ngv += rho_g * (d3 - e2g)
        v = self.K(u)
        r = v / Dr
        yn = G + S * r
        yn[pin] = 0.0
        yn[Pr] = nr
        yn[A_idx] = na
        for k, (_, i, vo, _) in enumerate(groups):
            yn[np.asarray(i)] = float(ngv[k]) * np.asarray(vo)
        if nb:                                              # a pinned bound takes what is left of its column's stationarity
            g = self.H(u) + self.c + self.Kt(yn / Dr)
            yb = yn[nv + no:]
            yb[pinb] = -g[jb] / Dc[jb]
            yn[nv + no:] = yb
        bad = int((abs(self.prox(r + yn) - r) > 1e-9 * (1.0 + abs(r))).sum())
        return (u, yn / Dr, v), -1 if stalled else bad

    def polish_rounds(self, point):
        """up to three polishes, each from the pieces at the last polished point; (accepted by the library's test, point)"""
        self.count['polish'] += 1
        for _ in range(3):
            point, bad = self.polish(*point)
            if self.official(*point)['worst'] <= self.tol:
                return True, point
            if bad <= 0 or bad > 1000:
                break
        return False, point

    def solve(self, maxit=20000, time_limit=3600.0, start=None):
        """start: the `state` of an earlier Result (used if it belongs to the same operator)"""
        gate, tol, q, m, L, P = Gate(self.tol), self.tol, self.q, self.m, lib(), self.P
        if start is not None and start.get('operator') is not self.T:
            start = None
        if start is not None:
            self.omega = start['omega']
        t0 = time.perf_counter()
        s, prop = (np.full(m, self.omega), self.w['prop']) if start is None else start['weights']
        self.w['prop'] = prop
        kept = self.inst.gram_parts
        if start is not None and kept is not None and kept[0] is self.T:
            self.part = kept[1]                             # the Gram matrices of the last solve: only changed voxels are updated
        s = self.factor(s, self.omega, prop)
        u = np.clip(np.zeros(q) if start is None else start['u'], P['lb'] / self.Dc, P['ub'] / self.Dc)
        y = np.zeros(m) if start is None else start['y'].copy()
        v = self.K(u)
        L.ra_loop_point(self.h, ptr(u), ptr(y), ptr(v))
        y0, v0 = y, v
        e0, e_last, status, it, since = np.inf, np.inf, 'ITER_LIMIT', 0, 0       # since: iterations since the restart
        fails, rejected, last_polish, moves = 0, None, -CHECK, np.empty(3)
        if self.verbose:
            print('%s: q %d, rows %d (voxels %d, other %d, bounds %d), nnz(A) %d, omega %.2e' % (
                self.inst.name, q, m, self.nv, self.no, self.nb, self.A.nnz, self.omega), flush=True)
        while it < maxit:
            if since == 0:
                L.ra_loop_run(self.h, 1, 1)
                e0 = L.ra_loop_residual(self.h)
                n = min(CHECK - 1, maxit - it - 1)
                it += 1
                L.ra_loop_run(self.h, n, 0); it += n
            else:
                n = min(CHECK, maxit - it)
                L.ra_loop_run(self.h, n, 0); it += n
            since += CHECK
            u, y, v = (self.vector(k) for k in (3, 4, 5))
            e = L.ra_loop_residual(self.h)
            (rp, rd, gap), pobj = self.own_residuals(u, y, v)
            own = max(rp, rd, gap)
            if self.verbose and it % 100 == 0:
                print('%7d  primal %.2e  dual %.2e  gap %.2e  objective %.10e  omega %.2e  restarts %d  factorizations %d  %.2f s' % (
                    it, rp, rd, gap, pobj, self.omega, self.count['restarts'], self.count['factorizations'], time.perf_counter() - t0), flush=True)
            if fails >= 2 and it - last_polish >= CHECK:
                code = self.class_code(y, v)
                if rejected is None or not np.array_equal(code, rejected):      # the polish depends on the pieces alone
                    last_polish = it
                    try:
                        ok, point = self.polish_rounds((u, y, v))
                    except (np.linalg.LinAlgError, MemoryError):
                        ok = False
                    if self.verbose:
                        print('%7d  polish %s' % (it, 'accepted' if ok else 'rejected'), flush=True)
                    if ok:
                        u, y, v = point; status = 'OPTIMAL'
                        break
                    rejected = code
            if gate.due(own):
                if gate.record(own, self.official(u, y, v)):
                    status = 'OPTIMAL'
                    break
                if own <= tol:
                    fails += 1
            if not np.isfinite(e) or time.perf_counter() - t0 > time_limit:
                status = 'TIME_LIMIT' if np.isfinite(e) else 'NUMERICAL'
                break
            restart = it == CHECK or e <= 0.2 * e0 or (e <= 0.5 * e0 and e > e_last) or since - 1 >= 0.36 * it
            e_last = e
            if restart:
                L.ra_moves(m, None, *(ptr(a) for a in (s, v, v0, y, y0, moves)))
                dv, dy = float(np.sqrt(moves[1])), float(np.sqrt(moves[2]))
                if 1e-16 < dv < 1e12 and 1e-16 < dy < 1e12:
                    self.omega *= float(np.exp(np.clip(0.5 * np.log(dy / dv), -np.log(10.0), np.log(10.0))))
                if own <= BUDGET_TOL:
                    self.w['budget'] = True
                new = self.new_weights(y, s)
                y0, v0 = y.copy(), v.copy()
                L.ra_moves(m, ptr(new), ptr(s), None, None, None, None, ptr(moves))
                if moves[0] > REFACTOR:
                    s = self.factor(new, self.omega, self.w['prop'])
                L.ra_loop_point(self.h, ptr(u), ptr(y), ptr(v))
                since, e_last = 0, np.inf
                self.count['restarts'] += 1
        t_solve = time.perf_counter() - t0
        u, y, v = u.copy(), y.copy(), v.copy()
        r = self.inst.result(status, it, *self.original(u, y, v), t_solve, self.setup_time,
                             dict(self.count, omega=self.omega, checks=gate.calls))
        r.state = dict(operator=self.T, u=u, y=y, omega=self.omega, weights=(s, self.w['prop']))
        if self.inst.memo.keep:
            self.inst.gram_parts = (self.T, self.part)
        return r
