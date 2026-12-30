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

"""PDHG in the metric of the Gram matrix of the structured operator, on the GPU.

  min_u 1/2 u'Hu + c'u + f(K u)          f = sum of the row functions (voxel functions, machine rows, groups) and of the
                                         indicators of the bounds of u, which are rows of K here (identity rows)

A step with positive row weights s (Sigma = diag(s)) is

  ubar = u - S^-1 (H u + c + K'y),   S = H + K' Sigma K,
  w    = y + Sigma K (2 ubar - u),   z = prox_f at w / Sigma,   ybar = w - Sigma z,

i.e. PDHG with the primal metric K' Sigma K (equivalently Douglas-Rachford splitting in the metric Sigma): one product
with K, one with K' and one solve with S.  S is a dense q x q matrix (q is a few thousand): it is refactorized when the
weights change, which they do only at restarts.  The points are combined by over-relaxation (rho = 1.6) and Anderson
acceleration (native/loop.cu).

Row weights.  A row on a linear piece of its function gets a small weight, a row on a quadratic piece the curvature of the
piece, a row at a kink or an active bound a large one; a row that moved between two restarts gets the secant slope of its
function between the two points, |dy| / |db|.  All weights are relative to a scale omega that balances the primal and the
dual movement.

Near the end, if the library's residuals stall at the rounding floor although the solver's own ones are below the
tolerance, the equality-constrained QP of the current pieces is solved in one factorization (polish).
"""
import ctypes
import time

import cupy as cp
import cupyx.scipy.linalg as cpl
import numpy as np

from . import device
from .gram import FoldedGram
from .native import addresses, lib, ptr
from .native_loop import Budget, Loop, MaxGroup, Span
from .recovery import operator_product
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


def _sync():
    cp.cuda.Stream.null.synchronize()


def scaling(K, Kt, spans):
    """Dr, Dc of the scaled operator Dr K Dc: square roots of the row and column sums of |K|, Dr uniform within every span of rows (the
    budget groups)"""
    Dr, Dc = (1.0 / cp.where(x > 0, cp.sqrt(x), 1.0) for x in (device.abs_sums(K), device.abs_sums(Kt)))
    for a, b in spans:
        Dr[a:b] = cp.exp(cp.log(Dr[a:b]).mean())
    return Dr, Dc


def _prepare(inst):
    """the scaled operator, with its factored form where that reads clearly fewer entries, and the scaled Hessian of the model"""
    P = inst.model
    spans = list(zip((P['budget']['start'] + P['nv']).tolist(), (P['budget']['stop'] + P['nv']).tolist()))

    def operator():
        A, T, one = P['A'], P['T'], cp.ones(P['A'].shape[0])
        K = operator_product(T, A)
        Kt = device.transposed(K)
        Dr, Dc = scaling(K, Kt, spans)
        T = device.scaled(T, Dr, cp.concatenate([one, Dc]))
        parts = None
        if A.nnz + T.nnz < 0.9 * K.nnz:
            A = device.scaled(A, None, Dc)
            parts = A, device.transposed(A), T, device.transposed(T)
        return Dr, Dc, device.scaled(K, Dr, Dc, in_place=True), device.scaled(Kt, Dc, Dr, in_place=True), T, parts
    out = inst.memo('gram operator', (P['A'], P['T'], spans), operator)
    return (P, *out, inst.memo('gram H', (P['H'], out[1]), lambda: device.scaled(P['H'], out[1], out[1])))


class GramPDHG:
    """One solve.  In scaled variables u~ = u / Dc, y~ = y / Dr, K~ = Dr K Dc; here u, y, v (= K u) are the scaled ones and
    `original` maps a point back."""

    def __init__(self, inst, tol, verbose=False):
        t0 = time.time()
        self.inst, self.tol, self.verbose = inst, tol, verbose
        self.P, self.Dr, self.Dc, K, Kt, T, parts, H = P, Dr, Dc, *_ = _prepare(inst)
        self.operator, self.nnz = K, K.nnz
        self.q, self.nv, self.no, self.nb = P['q'], P['nv'], P['no'], P['nb']
        q, m = self.q, K.shape[0]
        self.m, self.bcol, self.Dr2 = m, cp.asarray(P['bcol']), Dr * Dr
        self.c0 = cp.asarray(P['c']); self.c, self.cnorm = self.c0 * Dc, float(abs(self.c0).max())
        self.bud, self.mxg, self.spn = Budget(P['budget'], self.nv), MaxGroup(P['maxg']), Span(P['span'], self.nv)
        self.checker, memo = inst.checker, inst.memo
        # most updates are partial: few and large clusters
        self.gram = memo('gram clusters', (K,), lambda: FoldedGram(K, T, P['A'].shape[0], gain=0.01, sizes=(1024, 2048)))
        self.Hd = memo('gram dense H', (H,), H.toarray)
        self.part = None
        # the outer products of a full Gram matrix over the work of an iteration: where it is large a restart period is
        # long and gains from a longer memory of the acceleration
        nr = cp.diff(K.indptr).astype(cp.float64)
        self.memory = 30 if float((nr ** 2).sum()) / 2 / (2 * K.nnz + q * q) > 80.0 else 10
        self.count = dict(factorizations=0, restarts=0, polish=0)
        gdiag = memo('gram diagonal', (Kt,), lambda: Kt.power(2) @ cp.ones(m))
        hdiag = cp.diagonal(self.Hd)
        ok = (gdiag > 0) & (hdiag > 0)
        # omega starts from the scale of the quadratic term against K'K (geometric mean of the diagonal ratios)
        self.omega = float(cp.exp(cp.log(hdiag[ok] / gdiag[ok]).mean())) if bool(ok.any()) else 1.0
        device.trim()
        self.nat = Loop(K, Kt, H, P['H'], self.c, self.c0, Dr, Dc, P['f'], self.bud, self.mxg, self.spn, self.memory, RHO, memo('gram kernels', (K,), dict))
        if parts is not None:
            self.nat.factored(*parts)
        # state of the row weights (weights.cu): the class seen last and the one in use, changes of class, curvature, the last restart
        i8 = cp.int8
        self.state = [cp.full(m, -1, i8), cp.zeros(m, i8), cp.zeros(m), cp.ones(m), cp.empty(m), cp.empty(m), cp.empty(m, i8)]
        self.group, self.in_budget = cp.full(m, -1, i8), cp.zeros(m, i8)
        self.in_budget[self.bud.idx] = 1
        self.prop = cp.ones(m, i8)            # rows whose weight is a fixed multiple of omega
        self.first, self.budget_weights = True, False
        self.blocks = cp.empty(3 * ((m + 255) // 256))
        _sync(); self.setup_time = time.time() - t0

    # ---- products in scaled units ----
    def K(self, x):
        return self.nat.product(0, x)

    def Kt(self, y):
        return self.nat.product(1, y)

    def H(self, x):
        return self.nat.product(2, x)

    # ---- the metric ----
    def factor(self, wt, om, prop):
        """S = H + K' diag(w) K factorized for weights w close to wt (LAZY); returns w.  The Gram matrix is kept as
        G_fix + om G_prop (in G_prop the rows whose weight is a fixed multiple of omega), so a change of omega costs no
        Gram matrix and a restart only the outer products of the rows whose weight changed."""
        self.count['factorizations'] += 1
        L, q, m, gram, g = lib(), self.q, self.m, self.gram, self.part
        fresh = g is None
        if fresh:
            g = self.part = dict(a=cp.empty(m), b=cp.empty(m), Gf=cp.empty((q, q)), Gp=cp.empty((q, q)))
        s = cp.empty(m)
        L.rw_split(m, ptr(wt), ptr(prop), om, LAZY, int(fresh), ptr(g['a']), ptr(g['b']), ptr(s))
        v = [gram.weights(g[k]) for k in 'ab']
        if not fresh:
            d, count, n = [cp.empty(gram.n), cp.empty(gram.n)], cp.empty(3, cp.int32), (ctypes.c_int * 3)()
            L.rw_change(gram.n, *(ptr(a) for a in (*v, *g['v'], *d, count)), n)
            fresh = n[0] > 0.25 * gram.n
        for k, G in enumerate((g['Gf'], g['Gp'])):
            if fresh or n[k + 1]:
                gram.add(v[k] if fresh else d[k], G, fresh)
        if fresh:
            g['v'] = [a.copy() for a in v]
        S = cp.empty((q, q))
        L.rw_assemble(q, ptr(self.Hd), ptr(g['Gf']), ptr(g['Gp']), om, ptr(S))        # its upper triangle is what the factorization reads
        self.nat.factor(s, S, om)
        return s

    # ---- row weights ----
    def new_weights(self, y, s):
        """The weights of the classes at the prox point of the last step (weights s), replaced by secant weights where a row has moved
        between pieces since the last restart; the rows of budget groups keep the weight omega until budget_weights is set"""
        nat, bud, mxg, spn, m, own = self.nat, self.bud, self.mxg, self.spn, self.m, self.budget_weights
        new, prop, rule = cp.empty(m), cp.empty(m, cp.int8), (ctypes.c_double * 6)(self.omega, W_LO, W_HI, FLIP, W_MAX, SECANT)
        _, sdr, sig, *_ = nat.weights
        lib().rw_weights(m, addresses(nat.tables), *(ptr(a) for a in (nat.w, sdr, sig, nat.z, self.Dr, y, s)),
                         bud.idx.size if own else 0, ptr(bud.idx), ptr(bud.t), ptr(bud.cap), mxg.idx.size, ptr(mxg.idx),
                         spn.ng, spn.idx.size, *(ptr(a) for a in ((spn.ptr, spn.idx, spn.c, nat.span_th) if spn.ng else (None,) * 4)),
                         ptr(self.group), None if own else ptr(self.in_budget), ptr(self.in_budget), rule, int(self.first), addresses(self.state), ptr(new), ptr(prop))
        self.first, self.prop = False, prop
        return new

    def moves(self, a, s, v=None, v0=None, y=None, y0=None):
        """max |log(a / s)|, |sqrt(s) (v - v0)|, |(y - y0) / sqrt(s)|"""
        out = (ctypes.c_double * 3)()
        lib().rw_moves(self.m, *(ptr(x) for x in (a, s, v, v0, y, y0, self.blocks)), out)
        return tuple(out)

    # ---- points ----
    def original(self, u, y, v):
        """(u, multipliers of the structured rows) in original units: the multipliers are taken in the subdifferential of
        the row functions at the prox point, the slacks of max-type goals at their smallest value"""
        uo, r = u * self.Dc, v / self.Dr
        w = r + y * self.Dr
        z = self.nat.prox(w)
        if self.mxg.ng:
            uo[self.mxg.var] = self.mxg.excess(r[self.mxg.idx])
        return uo, self.checker.split(w - z, z)

    def official(self, u, y, v):
        return self.checker.residuals(*self.original(u, y, v))

    def own_residuals(self):
        """primal, dual and gap residual of the split form at the last step"""
        gmax, kmax, hmax, pmax, rmax, uhu, cu, yz, fz = self.nat.kkt()
        fz += self.P['const']
        pobj, dobj = 0.5 * uhu + cu + fz, -0.5 * uhu + fz - yz
        return (pmax / (1.0 + rmax), gmax / (1.0 + max(self.cnorm, kmax, hmax)), abs(pobj - dobj) / (1.0 + max(abs(pobj), abs(dobj)))), pobj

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
        d, limit = g.s * (w - z)[g.idx], cp.zeros(len(g.idx), bool)
        limit[g.last] = True
        return (d > 0) & ~limit, (d < 0) & ~limit, limit & ((g.th > 0) & (g.th < g.c))[g.gid]

    def class_code(self, y, v):
        """the piece of every row at the prox point (0 smooth, 1 pinned, 2 above the threshold of an active budget group, 3
        at the excess of a max-type group or the upper level of a span, 4 at its lower level): what a polish depends on"""
        w = v / self.Dr + y * self.Dr
        z, curv = self.nat.prox(w, True)
        code = (curv < 0.0).astype(cp.int8)
        if self.bud.ng:
            _, clamped, above = self._budget_classes(z, w)
            code[self.bud.idx] = cp.where(clamped, 1, cp.where(above, 2, 0)).astype(cp.int8)
        g = self.mxg
        if g.ng:
            on = g.s * (w[g.idx] - g.b) > g.th[g.gid]
            code[g.idx] = cp.where(on, cp.where(g.th[g.gid] > 0, 3, 1), 0).astype(cp.int8)
        g = self.spn
        if g.ng:
            up, dn, limit = self._span_classes(z, w)
            code[g.idx] = cp.where(up, 3, cp.where(dn, 4, cp.where(limit, 1, 0))).astype(cp.int8)
            code[g.idx[g.last]] += 2 * (g.th == g.c).astype(cp.int8)
        return code

    def polish(self, u, y, v):
        """the solution of the equality-constrained QP of the pieces at the prox point of (u, y, v), as a point (u, y, v),
        and the number of rows whose multiplier then leaves its piece (-1: the pieces are inconsistent)"""
        m, q, nv, no, nb = self.m, self.q, self.nv, self.no, self.nb
        Dr, Dc, Dr2, bud, mxg, spn = self.Dr, self.Dc, self.Dr2, self.bud, self.mxg, self.spn
        w = v / Dr + y * Dr
        z, curv = self.nat.prox(w, True)
        yh = w - z
        pin = curv < 0.0                                    # rows held at a kink or bound; the others are S r + G
        S = cp.where(pin, 0.0, curv)
        G = cp.where(pin, 0.0, yh - S * z)
        groups = []                                         # active budget groups: (group, rows, volumes, right-hand side)
        if bud.ng:
            atcap, clamped, above = self._budget_classes(z, w)
            pin[bud.idx] = clamped; S[bud.idx] = 0.0; G[bud.idx] = 0.0
            lam, gid, ab, cap = (cp.asnumpy(a) for a in (bud.lam, bud.gid, above, atcap))
            vol, t, capv, idx = (cp.asnumpy(a) for a in (bud.vol, bud.t, bud.cap, bud.idx))
            for k in range(bud.ng):
                sel = (gid == k) & ab
                if lam[k] > 0 and sel.any():
                    cc = (gid == k) & cap
                    d = float(bud.L[k]) + float((vol[sel] * t[sel]).sum()) - float((vol[cc] * (capv[cc] - t[cc])).sum())
                    groups.append((k, idx[sel], vol[sel], d))
        # the rows A_idx sit at levels that are unknowns ex with the costs c_A,  r = A_b + N ex:  parts (A_idx, A_b, N, c_A, ex)
        none = cp.zeros(0)
        moving = [(cp.zeros(0, cp.int64), none, cp.zeros((0, 0)), none, none)]
        # rows of a max-type group with a positive excess th: those above it sit at s_i (r_i - b_i) = ex_g with cost c_g; in a group at
        # zero excess the rows at s_i (r_i - b_i) = 0 are pinned
        if mxg.ng:
            th = mxg.th
            on = mxg.s * (w[mxg.idx] - mxg.b) > th[mxg.gid]
            active = th > 0
            act = on & active[mxg.gid]
            S[mxg.idx] = cp.where(on, 0.0, S[mxg.idx]); G[mxg.idx] = cp.where(on, 0.0, G[mxg.idx])
            pin[mxg.idx] = pin[mxg.idx] | (on & ~act)
            k = cp.flatnonzero(act)
            N = cp.zeros((len(k), mxg.ng)); N[cp.arange(len(k)), mxg.gid[k]] = 1.0 / mxg.s[k]
            moving.append((mxg.idx[k], mxg.b[k], N[:, cp.flatnonzero(active)], mxg.c[active], th[active]))
        # rows of a span with a positive multiplier th: the upper ones sit at the level hi, the lower ones at lo; the limit is hi - lo
        # when th is below the weight c, else hi has the cost c and lo the cost -c.  A level at its bound does not move.
        if spn.ng:
            hi, lo, _ = spn.levels(z[spn.idx])
            up, dn, limit = self._span_classes(z, w)
            on, full = spn.th > 0, cp.where(spn.th == spn.c, spn.c, 0.0)
            if bool((on & (hi <= lo)).any()):
                raise np.linalg.LinAlgError('all members of a span are equal')
            S[spn.idx] = 0.0; G[spn.idx] = 0.0
            G[spn.idx[spn.last]] = -full * spn.s[spn.last]
            at = cp.flatnonzero(up | dn | limit)
            k, g, x = cp.arange(len(at)), spn.gid[at], cp.concatenate([hi, lo])
            free = cp.concatenate([on, on]) & (abs(x - cp.concatenate([spn.least, spn.most])) > 1e-12 * (1.0 + abs(x)))
            N = cp.zeros((len(at), 2 * spn.ng))                                                     # r = b + N (hi, lo)
            N[k, g], N[k, spn.ng + g] = (up | limit)[at] / spn.s[at], cp.where(limit, -1.0, dn)[at] / spn.s[at]
            moving.append((spn.idx[at], spn.b[at] + N @ cp.where(free, 0.0, x), N[:, cp.flatnonzero(free)], cp.concatenate([full, -full])[free], x[free]))
        A_idx, A_b, c_A, ex = (cp.concatenate([e[k] for e in moving]) for k in (0, 1, 3, 4))
        N, i, j = cp.zeros((len(A_idx), len(ex))), 0, 0
        for e in moving:
            N[i:i + e[2].shape[0], j:j + e[2].shape[1]] = e[2]
            i += e[2].shape[0]; j += e[2].shape[1]
        nA = len(ex)
        maxed = cp.zeros(m, bool); maxed[A_idx] = True
        pinb = pin[nv + no:]
        jb = self.bcol[pinb]
        fixed = cp.zeros(q, bool); fixed[jb] = True
        pinr = pin.copy(); pinr[nv + no:] = False           # the pinned rows that are equations (not bounds)
        Pr = cp.where(pinr)[0]
        ng = len(groups)
        a_list = [self.Kt(cp.asarray(np.bincount(i, weights=vo, minlength=m)) / Dr) for _, i, vo, _ in groups]
        d_g = cp.asarray([d for _, _, _, d in groups])
        # method of multipliers on one factorization: the equations enter the matrix with a large penalty weight, and
        # the exact KKT system is solved by iterative refinement.  Unknowns: u and the excesses ex.
        pen = 1e5 * self.omega
        rho_r, rho_A = pen * Dr2[Pr], pen * Dr2[A_idx]
        rho_g = cp.asarray([pen * float(Dr2[cp.asarray(i)].mean()) / float((vo * vo).sum()) for _, i, vo, _ in groups])
        wS = S / Dr2
        F = cp.where(~fixed)[0]; nF = len(F)
        M = self.Hd + self.gram(wS + cp.where(pinr | maxed, pen, 0.0))
        for k, a in enumerate(a_list):
            M += (float(rho_g[k]) * a)[:, None] * a[None, :]
        Me = cp.zeros((nF + nA, nF + nA))
        Me[:nF, :nF] = M[F][:, F]; del M
        if nA:
            rows = device.transposed(device.select(self.operator, A_idx))
            Me[:nF, nF:] = -(rows @ ((rho_A / Dr[A_idx])[:, None] * N))[F]
            Me[nF:, :nF] = Me[:nF, nF:].T
            Me[nF:, nF:] = N.T @ (rho_A[:, None] * N)
        d = cp.arange(nF + nA)
        Me[d, d] += 1e-12 * float(cp.diagonal(Me).max())
        L = cp.linalg.cholesky(Me); del Me
        solve = lambda b: cpl.solve_triangular(L, cpl.solve_triangular(L, b, lower=True), lower=True, trans=1)
        g0 = self.c + self.Kt(G / Dr)

        def rows_t(nr, na):
            e = cp.zeros(m); e[Pr] = nr; e[A_idx] = na
            return e / Dr

        def excess_t(na):
            return -(N.T @ na)

        def lhs(r, x, ex):
            return r[Pr], r[A_idx] - N @ ex, cp.stack([a @ x for a in a_list]) if ng else cp.zeros(0)
        amax = lambda a: float(abs(a).max()) if a.size else 0.0
        u = u.copy(); u[jb] = z[nv + no:][pinb] / Dc[jb]
        nr, na, ngv = yh[Pr].copy(), yh[A_idx].copy(), cp.asarray([float(bud.lam[k]) for k, _, _, _ in groups])
        v = self.K(u)
        scale1, scale2 = 1.0 + amax(g0), 1.0 + amax(v / Dr)
        hist, stalled = [], False
        for it in range(30):
            c1, c2, c3 = lhs(v / Dr, u, ex)
            e2r, e2a, e2g = z[Pr] - c1, A_b - c2, d_g - c3
            kt = self.Kt(wS * v + rows_t(nr - rho_r * e2r, na - rho_A * e2a))
            gx, pn = cp.zeros(q), self.Kt(rows_t(rho_r * e2r, rho_A * e2a))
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
            sol = solve(cp.concatenate([rhs_u[F], rhs_x]))
            dx = cp.zeros(q); dx[F] = sol[:nF]; dex = sol[nF:]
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
            yn[cp.asarray(i)] = float(ngv[k]) * cp.asarray(vo)
        if nb:                                              # a pinned bound takes what is left of its column's stationarity
            g = self.H(u) + self.c + self.Kt(yn / Dr)
            yb = yn[nv + no:]
            yb[pinb] = -g[jb] / Dc[jb]
            yn[nv + no:] = yb
        bad = int((abs(self.nat.prox(r + yn) - r) > 1e-9 * (1.0 + abs(r))).sum())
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

    # ---- the iteration ----
    def solve(self, maxit=20000, time_limit=3600.0, start=None):
        """start: the `state` of an earlier Result (used if it belongs to the same operator)"""
        if start is not None and start.get('operator') is not self.operator:
            start = None
        if start is not None:
            self.omega = start['omega']
        device.trim()
        nat, gate, tol, q, m = self.nat, Gate(self.tol), self.tol, self.q, self.m
        t0 = time.time()
        s, prop = (cp.full(m, self.omega), self.prop) if start is None else start['weights']
        self.prop = prop
        kept = self.inst.gram_parts
        if start is not None and kept is not None and kept[0] is self.operator:
            self.part = kept[1]                              # the Gram matrices of the last solve: only changed rows are updated
        s = self.factor(s, self.omega, prop)
        lb, ub = (cp.asarray(self.P[k]) / self.Dc for k in ('lb', 'ub'))
        u, y = cp.clip(cp.zeros(q) if start is None else start['u'], lb, ub), cp.zeros(m) if start is None else start['y'].copy()
        v = self.K(u)
        y0, v0 = y.copy(), v.copy()
        nat.point(u, y, v)
        k, e0, e_last, status = 0, np.inf, np.inf, 'ITER_LIMIT'
        fails, rejected = 0, None            # library tests failed with own residuals below tol; pieces of the last rejected polish
        last_polish = -CHECK
        if self.verbose:
            print('%s: q %d, rows %d (voxels %d, other %d, bounds %d), nnz(K) %d, omega %.2e' % (
                self.inst.name, q, m, self.nv, self.no, self.nb, self.nnz, self.omega), flush=True)
        for it in range(1, maxit + 1):
            nat.step()
            u, y, v = nat.ut, nat.yt, nat.vt
            check = it % CHECK == 0
            if check or k == 0:
                e = lib().rw_residual(m, *(ptr(a) for a in (s, self.Dr, nat.z, v, self.blocks)))      # the fixed-point residual in the metric of the step
                if k == 0:
                    e0 = e
            if check:
                (rp, rd, gap), pobj = self.own_residuals()
                own = max(rp, rd, gap)
                if self.verbose and it % 100 == 0:
                    print('%7d  primal %.2e  dual %.2e  gap %.2e  objective %.10e  omega %.2e  restarts %d  factorizations %d  %.2f s' % (
                        it, rp, rd, gap, pobj, self.omega, self.count['restarts'], self.count['factorizations'], time.time() - t0), flush=True)
                if fails >= 2 and it - last_polish >= CHECK:
                    code = self.class_code(y, v)
                    if rejected is None or not bool((code == rejected).all()):      # the polish depends on the pieces alone
                        last_polish = it
                        try:
                            ok, point = self.polish_rounds((u, y, v))
                        except (np.linalg.LinAlgError, cp.cuda.memory.OutOfMemoryError):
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
                if not np.isfinite(e) or time.time() - t0 > time_limit:
                    status = 'TIME_LIMIT' if np.isfinite(e) else 'NUMERICAL'
                    break
                restart = it == CHECK or e <= 0.2 * e0 or (e <= 0.5 * e0 and e > e_last) or k >= 0.36 * it
                e_last = e
                if restart:
                    _, dv, dy = self.moves(None, s, v, v0, y, y0)
                    if 1e-16 < dv < 1e12 and 1e-16 < dy < 1e12:
                        self.omega *= float(np.exp(np.clip(0.5 * np.log(dy / dv), -np.log(10.0), np.log(10.0))))
                    if own <= BUDGET_TOL:
                        self.budget_weights = True
                    new = self.new_weights(y, s)
                    if self.moves(new, s)[0] > REFACTOR:
                        s = self.factor(new, self.omega, self.prop)
                    y0, v0 = y.copy(), v.copy()
                    nat.point(u, y, v)
                    k, e_last = 0, np.inf
                    self.count['restarts'] += 1
                    continue
            nat.anderson(); k += 1
        _sync()
        t_solve = time.time() - t0
        info = dict(self.count, omega=self.omega, checks=gate.calls)
        r = self.inst.result(status, it, *self.original(u, y, v), t_solve, self.setup_time, info)
        r.state = dict(operator=self.operator, u=u.copy(), y=y.copy(), omega=self.omega, weights=(s, self.prop))
        if self.inst.memo.keep:
            self.inst.gram_parts = (self.operator, self.part)
        return r
