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
import time

import cupy as cp
import cupyx.scipy.linalg as cpl
import cupyx.scipy.sparse as csp
import numpy as np
import scipy.sparse as sp

from . import device, factored
from .gram import ClusterGram
from .model import scaling
from .native_loop import DualStep, Loop
from .prox import PWQ, Budget, MaxGroup, curvature
from .spmv import SpMV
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

_NOFMA = ('--fmad=false',)
_PROX_ARG = cp.ElementwiseKernel('float64 w, float64 s, float64 dr, float64 dr2', 'float64 arg, float64 sg', 'arg = w / (s * dr); sg = s * dr2',
                                 'gram_prox_arg', options=_NOFMA)
# class of a row (0 linear piece, 1 quadratic piece, 2 kink / bound / equation) from the curvature at its prox point; a
# change is applied when two consecutive restarts agree on it; the weight of the class; prop: the weight is a fixed
# multiple of omega
_CLASS_WEIGHT = cp.ElementwiseKernel(
    'float64 cv, int8 ovr, float64 dr2, float64 om, int32 init, float64 llo, float64 lhi, float64 gamma, float64 smax',
    'int8 seen, int8 cls, float64 nflip, float64 curv, float64 wnew, bool prop',
    '''signed char c = ovr >= 0 ? ovr : (cv < 0.0 ? 2 : (cv > 0.0 ? 1 : 0));
       bool change = (!init ? (c == seen) : true) && (c != cls);
       if (!init && change) nflip += 1.0;
       if (change) cls = c;
       if (c == 1) curv = cv / dr2;
       seen = c;
       double L = llo;
       if (cls == 2) L = lhi;
       else if (cls == 1) { L = log(curv / om); L = L < llo ? llo : (L > lhi ? lhi : L); }
       double nw = om * exp(pow(gamma, nflip) * L);
       nw = nw < smax ? nw : smax;
       wnew = nw;
       prop = (nw < smax) && ((cls != 1) || (L <= llo) || (L >= lhi));''', 'gram_class_weight', options=_NOFMA)
# the change of the two parts of the weights (fixed part a, part b that is a multiple of omega) against the ones the Gram
# matrices hold; ch packs three counts for one read: rows that change, rows of da, rows of db
_DELTA = cp.ElementwiseKernel(
    'bool prop, float64 wt, float64 om, float64 fa, float64 fb, float64 lazy', 'float64 da, float64 db, float64 an, float64 bn, int64 ch',
    '''double a_ = prop ? 0.0 : wt, b_ = prop ? wt / om : 0.0;
       if (fabs(log(wt / (fa + om * fb))) <= lazy) { a_ = fa; b_ = fb; }
       double da_ = fabs(a_ - fa) > 1e-9 * fmax(a_, fa) ? a_ - fa : 0.0;
       double db_ = fabs(b_ - fb) > 1e-9 * fmax(b_, fb) ? b_ - fb : 0.0;
       da = da_; db = db_; an = fa + da_; bn = fb + db_;
       ch = (long long)(da_ != 0.0 || db_ != 0.0) + ((long long)(da_ != 0.0) << 21) + ((long long)(db_ != 0.0) << 42);''',
    'gram_delta', options=_NOFMA)
_MOVE_V = cp.ElementwiseKernel('float64 s, float64 a, float64 b', 'float64 o', 'o = sqrt(s) * (a - b)', 'gram_move_v', options=_NOFMA)
_MOVE_Y = cp.ElementwiseKernel('float64 s, float64 a, float64 b', 'float64 o', 'o = (a - b) / sqrt(s)', 'gram_move_y', options=_NOFMA)
_MAX_LOG_RATIO = cp.ReductionKernel('float64 a, float64 b', 'float64 y', 'fabs(log(a / b))', 'max(a, b)', 'y = a', '0.0', 'gram_max_log_ratio')
_ASSEMBLE = cp.ElementwiseKernel('float64 h, float64 gf, float64 gp, float64 om', 'float64 s', 's = h + gf + om * gp', 'gram_assemble')
_M21 = (1 << 21) - 1


def _norm(x):
    return float(cp.linalg.norm(x))


def _sync():
    cp.cuda.Stream.null.synchronize()


def _diagonal(M):
    """the diagonal of a canonical device CSR matrix"""
    n = min(M.shape)
    rows = cp.repeat(cp.arange(M.shape[0], dtype=cp.int64), cp.diff(M.indptr.astype(cp.int64)))
    on = (rows == M.indices.astype(cp.int64)) & (rows < n)
    d = cp.zeros(n)
    d[rows[on]] = M.data[on]
    return d


def _scaled(M, dl, dr):
    """diag(dl) M diag(dr) on the device"""
    r = device.scale(M, dl, dr, host=False)
    return r[1] if r is not None else csp.csr_matrix((sp.diags(dl) @ M @ sp.diags(dr)).tocsr())


def _prepare(inst):
    """the model with the bounds of u as rows, scaled, on the device"""
    P = inst.model
    bcol = np.where(np.isfinite(P['lb']) | np.isfinite(P['ub']))[0]
    e = np.zeros(0)
    bounds = PWQ(len(bcol), np.zeros(0, np.int64), e, e, e, e, P['lb'][bcol], P['ub'][bcol])
    spans = [(g['rows'].start, g['rows'].stop) for g in P['groups']]
    Dr, Dc, Kg, Ktg = inst.memo('gram K', (P['K'], bcol, spans), lambda: _scaled_operator(P, bcol))
    Hg = inst.memo('gram H', (P['H'], Dc), lambda: _sorted(_scaled(P['H'], Dc, Dc)))
    return dict(P=P, nb=len(bcol), bcol=bcol, bounds=bounds, Dr=Dr, Dc=Dc, Kg=Kg, Ktg=Ktg, Hg=Hg)


def _sorted(M):
    M.sum_duplicates(); M.sort_indices()
    return M


def _scaled_operator(P, bcol):
    """Dr, Dc and the scaled K (bounds as unit rows below) with its transpose"""
    K, q, nb = P['K'], P['q'], len(bcol)
    if isinstance(K, device.LazyCSR):
        unit = (cp.arange(nb + 1, dtype=cp.int32), cp.asarray(bcol.astype(np.int32)), cp.ones(nb), (nb, q))
        Kx = device.vstack_rows([((K._d.indptr, K._d.indices, K._d.data, K.shape), np.arange(K.shape[0])), (unit, np.arange(nb))], q, lazy=True)
    else:
        Kx = sp.vstack([K, sp.csr_matrix((np.ones(nb), (np.arange(nb), bcol)), shape=(nb, q))]).tocsr()
    Dr, Dc = scaling(Kx, P['groups'], P['nv'])
    Kg = _scaled(Kx, Dr, Dc)
    device.forget(Kx)
    device.trim()
    Kg.sum_duplicates()
    return Dr, Dc, Kg, _sorted(Kg.T.tocsr())


class GramPDHG:
    """One solve.  Arrays with the suffix ~ of the paper are scaled: u~ = u / Dc, y~ = y / Dr, K~ = Dr K Dc; here u, y, v (=
    K u) are the scaled ones and `original` maps a point back."""

    def __init__(self, inst, tol, verbose=False):
        device.trim()
        t0 = time.time()
        self.inst, self.tol, self.verbose = inst, tol, verbose
        pre = _prepare(inst)
        self.P = P = pre['P']
        self.Dr, self.Dc, self.Kg, self.Ktg, self.Hg = (pre[k] for k in ('Dr', 'Dc', 'Kg', 'Ktg', 'Hg'))
        self.q, self.nv, self.no, self.nb = P['q'], P['nv'], P['no'], pre['nb']
        self.m = self.nv + self.no + self.nb
        self.K, self.Kt, self.H = SpMV(self.Kg), SpMV(self.Ktg), SpMV(self.Hg)
        self.H0 = device.to_device(P['H'])
        self.Drg, self.Dcg = cp.asarray(self.Dr), cp.asarray(self.Dc)
        self.Dr2 = self.Drg * self.Drg
        self.c0 = cp.asarray(P['c']); self.c = self.c0 * self.Dcg
        nv, no = self.nv, self.no
        self.blocks = [(slice(0, nv), P['fv']), (slice(nv, nv + no), P['fo']), (slice(nv + no, self.m), pre['bounds'])]
        self.bcol = cp.asarray(pre['bcol'])
        self.bud, self.mxg = Budget(P['groups'], nv), MaxGroup(P['maxg'])
        self.checker = inst.checker
        nr = np.diff(cp.asnumpy(self.Kg.indptr)).astype(float)
        # the outer products of a full Gram matrix over the work of an iteration: where it is large a restart period is
        # long and gains from a longer memory of the acceleration
        self.memory = 30 if (nr ** 2).sum() / 2 / (2 * self.Kg.nnz + self.q * self.q) > 80.0 else 10
        self.ones = cp.ones(self.m)
        self.count = dict(factorizations=0, restarts=0, polish=0)
        self._gram_setup()
        gdiag = inst.memo('gram diagonal', (self.Kg,), lambda: self.Ktg.power(2) @ self.ones)
        hdiag = _diagonal(self.Hg)
        ok = (gdiag > 0) & (hdiag > 0)
        # omega starts from the scale of the quadratic term against K'K (geometric mean of the diagonal ratios)
        self.omega = float(cp.exp(cp.log(hdiag[ok] / gdiag[ok]).mean())) if bool(ok.any()) else 1.0
        # state of the row weights
        m = self.m
        self.w = dict(cls=cp.zeros(m, cp.int8), seen=cp.full(m, -1, cp.int8), nflip=cp.zeros(m), curv=cp.ones(m), init=True,
                      override=cp.full(m, -1, cp.int8), prop=cp.ones(m, bool), budget=False, last=None)
        self.setup_time = time.time() - t0

    def _gram_setup(self):
        Kg = self.Kg
        self.gram = self.inst.memo('gram clusters', (Kg,), lambda: ClusterGram(
            device.LazyCSR(Kg) if Kg.has_canonical_format else Kg.get(), dev=(Kg.indptr, Kg.indices, Kg.data), dev_sorted=True,
            gain=0.01, sizes=(1024, 2048)))          # most updates are partial: few and large clusters
        self.Hd = self.inst.memo('gram dense H', (self.Hg,), self.Hg.toarray)
        self.part = None

    # ---- the metric ----
    def factor(self, wt, om, prop):
        """S = H + K' diag(w) K factorized for weights w close to wt (LAZY); returns w.  The Gram matrix is kept as
        G_fix + om G_prop (in G_prop the rows whose weight is a fixed multiple of omega), so a change of omega costs no
        Gram matrix and a restart only the outer products of the rows whose weight changed."""
        self.count['factorizations'] += 1
        self.nat.bud_ref = float(om)              # the shifts of the budget rows are relative to the scale
        g = self.part
        full = g is None
        if not full:
            da, db, an, bn, ch = _DELTA(prop, wt, om, g['a'], g['b'], LAZY)
            c = int(ch.sum())
            full = (c & _M21) > 0.25 * self.m
        if full:
            a, b = cp.where(prop, 0.0, wt), cp.where(prop, wt / om, 0.0)
            if g is None:
                self.part = g = dict(Gf=cp.empty((self.q, self.q)), Gp=cp.empty((self.q, self.q)))
            else:
                keep = abs(cp.log(wt / (g['a'] + om * g['b']))) <= LAZY
                a, b = cp.where(keep, g['a'], a), cp.where(keep, g['b'], b)
            g.update(a=a, b=b)
            self.gram(a, out=g['Gf'], zero=True, mirror=False)
            self.gram(b, out=g['Gp'], zero=True, mirror=False)
        else:
            if (c >> 21) & _M21:
                self.gram(da, out=g['Gf'], zero=False, mirror=False)
            if c >> 42:
                self.gram(db, out=g['Gp'], zero=False, mirror=False)
            g['a'], g['b'] = an, bn
        S = _ASSEMBLE(self.Hd, g['Gf'], g['Gp'], om)      # its upper triangle is what the factorization reads
        wt = g['a'] + om * g['b']
        self.nat.factor(wt, S)
        return wt

    # ---- row weights ----
    def class_weights(self, w, s):
        """the weights of the classes at the prox point of w (the argument of the last dual step, weights s)"""
        st, om, m = self.w, self.omega, self.m
        arg, sg = _PROX_ARG(w, s, self.Drg, self.Dr2)
        cv = cp.empty(m)
        for sl, f in self.blocks:
            curvature(f, arg[sl], sg[sl], cv[sl])
        ovr, bud, mxg = st['override'], self.bud, self.mxg
        if bud.ng and st['budget']:            # a row of a budget group: at a kink when the projection clamps it
            zb, vb = self.nat.z[bud.idx], arg[bud.idx]
            ovr[bud.idx] = cp.where((zb >= bud.cap) | ((vb > bud.t) & (zb <= bud.t)), 2, 0).astype(cp.int8)
        if mxg.ng:                             # a row of a max-type group: an equation when it carries a multiplier
            ai = arg[mxg.idx]
            ovr[mxg.idx] = cp.where(abs(ai - mxg.prox(ai, sg[mxg.idx])) > 0, 2, 0).astype(cp.int8)
        new, prop = cp.empty(m), cp.empty(m, bool)
        _CLASS_WEIGHT(cv, ovr, self.Dr2, om, np.int32(st['init']), np.log(W_LO), np.log(W_HI), FLIP, W_MAX,
                      st['seen'], st['cls'], st['nflip'], st['curv'], new, prop)
        st['init'] = False
        if bud.ng and not st['budget']:
            new[bud.idx] = om; prop[bud.idx] = True
        st['prop'] = prop
        return new

    def new_weights(self, y, s):
        """class weights, replaced by secant weights where a row has moved between pieces since the last restart"""
        st, om, nat = self.w, self.omega, self.nat
        new = self.class_weights(nat.w, s)
        cls, b = st['seen'], self.Drg * nat.z
        if st['last'] is not None:
            b0, y0, cls0 = st['last']
            db, dy = abs(b - b0), abs(y - y0)
            moved = (db > 1e-10 * (1.0 + abs(b))) | (dy > 1e-10 * (1.0 + abs(y)))
            slope = cp.where(db > 0, dy / cp.maximum(db, 1e-300), cp.inf)
            sec = om * cp.clip(slope / om, W_LO, W_HI)
            differs = abs(cp.log(sec / new)) > 1e-3
            sec = cp.exp((1.0 - SECANT) * cp.log(s) + SECANT * cp.log(sec))
            pick = moved & ((cls != cls0) | differs)
            if self.bud.ng:
                pick[self.bud.idx] = False
            new = cp.where(pick, sec, new)
            st['prop'] = st['prop'] & ~pick
        st['last'] = (b.copy(), y.copy(), cls.copy())
        return new

    # ---- points ----
    def prox(self, w):
        """argmin f(r) + 1/2 |r - w|^2 in the original row units"""
        r = cp.empty(self.m)
        for sl, f in self.blocks:
            r[sl] = f.prox(cp.ascontiguousarray(w[sl]), self.ones[sl])
        if self.bud.ng:
            r[self.bud.idx] = self.bud.project(w[self.bud.idx])
        if self.mxg.ng:
            r[self.mxg.idx] = self.mxg.prox(w[self.mxg.idx], self.ones[self.mxg.idx])
        return r

    def original(self, u, y, v):
        """(u, multipliers of the structured rows) in original units: the multipliers are taken in the subdifferential of
        the row functions at the prox point, the slacks of max-type goals at their smallest value"""
        uo, r = u * self.Dcg, v / self.Drg
        w = r + y * self.Drg
        z = self.prox(w)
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
    def _curvatures(self, w):
        return cp.concatenate([curvature(f, cp.ascontiguousarray(w[sl]), self.ones[sl]) for sl, f in self.blocks if f.n])

    def _budget_classes(self, z, w):
        """rows of the budget groups at their cap, clamped (at the cap or the threshold), and above the threshold in an
        active group"""
        b = self.bud
        zb, wb = z[b.idx], w[b.idx]
        eps = 1e-12 * (1.0 + abs(zb))
        atcap = zb >= b.cap - eps
        clamped = atcap | ((wb > b.t) & (zb <= b.t + eps))
        return atcap, clamped, (wb > b.t) & ~clamped & (b.lam[b.gid] > 0)

    def class_code(self, y, v):
        """the piece of every row at the prox point (0 smooth, 1 pinned, 2 above the threshold of an active budget group, 3
        at the excess of a max-type group): what a polish depends on"""
        w = v / self.Drg + y * self.Drg
        z = self.prox(w)
        code = (self._curvatures(w) < 0.0).astype(cp.int8)
        if self.bud.ng:
            _, clamped, above = self._budget_classes(z, w)
            code[self.bud.idx] = cp.where(clamped, 1, cp.where(above, 2, 0)).astype(cp.int8)
        g = self.mxg
        if g.ng:
            on = g.s * (w[g.idx] - g.b) > g.th[g.gid]
            code[g.idx] = cp.where(on, cp.where(g.th[g.gid] > 0, 3, 1), 0).astype(cp.int8)
        return code

    def polish(self, u, y, v):
        """the solution of the equality-constrained QP of the pieces at the prox point of (u, y, v), as a point (u, y, v),
        and the number of rows whose multiplier then leaves its piece (-1: the pieces are inconsistent)"""
        m, q, nv, no, nb = self.m, self.q, self.nv, self.no, self.nb
        Drg, Dcg, Dr2, bud, mxg = self.Drg, self.Dcg, self.Dr2, self.bud, self.mxg
        w = v / Drg + y * Drg
        z = self.prox(w)
        yh = w - z
        curv = self._curvatures(w)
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
                    d = bud.Lh[k] + float((vol[sel] * t[sel]).sum()) - float((vol[cc] * (capv[cc] - t[cc])).sum())
                    groups.append((k, idx[sel], vol[sel], d))
        # rows of a max-type group with a positive excess th: those above it sit at s_i (r_i - b_i) = ex_g, a new unknown
        # with cost c_g; in a group at zero excess the rows at s_i (r_i - b_i) = 0 are pinned
        maxed = cp.zeros(m, bool)
        A_idx = A_g = cp.zeros(0, cp.int64); A_s = A_b = c_A = ex = cp.zeros(0); nA = 0
        if mxg.ng:
            th = mxg.th
            on = mxg.s * (w[mxg.idx] - mxg.b) > th[mxg.gid]
            active = cp.asnumpy(th > 0)
            act = on & cp.asarray(active)[mxg.gid]
            S[mxg.idx] = cp.where(on, 0.0, S[mxg.idx]); G[mxg.idx] = cp.where(on, 0.0, G[mxg.idx])
            pin[mxg.idx] = pin[mxg.idx] | (on & ~act)
            maxed[mxg.idx] = act
            gl = np.where(active)[0]; nA = len(gl)
            if nA:
                pos = -np.ones(mxg.ng, np.int64); pos[gl] = np.arange(nA)
                A_idx, A_s, A_b = mxg.idx[act], mxg.s[act], mxg.b[act]
                A_g = cp.asarray(pos[cp.asnumpy(mxg.gid)[cp.asnumpy(act)]])
                c_A, ex = mxg.c[cp.asarray(gl)], th[cp.asarray(gl)].copy()
        pinb = pin[nv + no:]
        jb = self.bcol[pinb]
        fixed = cp.zeros(q, bool); fixed[jb] = True
        pinr = pin.copy(); pinr[nv + no:] = False           # the pinned rows that are equations (not bounds)
        Pr = cp.where(pinr)[0]
        ng = len(groups)
        a_list = [self.Kt(cp.asarray(np.bincount(i, weights=vo, minlength=m)) / Drg) for _, i, vo, _ in groups]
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
        for k in range(nA):
            sel = A_g == k
            e = cp.zeros(m); e[A_idx[sel]] = (rho_A[sel] / A_s[sel]) / Drg[A_idx[sel]]
            Me[:nF, nF + k] = -self.Kt(e)[F]; Me[nF + k, :nF] = Me[:nF, nF + k]
            Me[nF + k, nF + k] = float((rho_A[sel] / (A_s[sel] * A_s[sel])).sum())
        d = cp.arange(nF + nA)
        Me[d, d] += 1e-12 * float(cp.diagonal(Me).max())
        L = cp.linalg.cholesky(Me); del Me
        solve = lambda b: cpl.solve_triangular(L, cpl.solve_triangular(L, b, lower=True), lower=True, trans=1)
        g0 = self.c + self.Kt(G / Drg)

        def rows_t(nr, na):
            e = cp.zeros(m); e[Pr] = nr; e[A_idx] = na
            return e / Drg

        def excess_t(na):
            return -cp.bincount(A_g, weights=na / A_s, minlength=nA) if nA else cp.zeros(0)

        def lhs(r, x, ex):
            return r[Pr], r[A_idx] - ex[A_g] / A_s, cp.stack([a @ x for a in a_list]) if ng else cp.zeros(0)
        amax = lambda a: float(abs(a).max()) if a.size else 0.0
        u = u.copy(); u[jb] = z[nv + no:][pinb] / Dcg[jb]
        nr, na, ngv = yh[Pr].copy(), yh[A_idx].copy(), cp.asarray([float(bud.lam[k]) for k, _, _, _ in groups])
        v = self.K(u)
        scale1, scale2 = 1.0 + amax(g0), 1.0 + amax(v / Drg)
        hist, stalled = [], False
        for it in range(30):
            c1, c2, c3 = lhs(v / Drg, u, ex)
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
            d1, d2, d3 = lhs(dv / Drg, dx, dex)
            u += dx; ex = ex + dex; v += dv
            nr += rho_r * (d1 - e2r); na += rho_A * (d2 - e2a); ngv += rho_g * (d3 - e2g)
        v = self.K(u)
        r = v / Drg
        yn = G + S * r
        yn[pin] = 0.0
        yn[Pr] = nr
        yn[A_idx] = na
        for k, (_, i, vo, _) in enumerate(groups):
            yn[cp.asarray(i)] = float(ngv[k]) * cp.asarray(vo)
        if nb:                                              # a pinned bound takes what is left of its column's stationarity
            g = self.H(u) + self.c + self.Kt(yn / Drg)
            yb = yn[nv + no:]
            yb[pinb] = -g[jb] / Dcg[jb]
            yn[nv + no:] = yb
        bad = int((abs(self.prox(r + yn) - r) > 1e-9 * (1.0 + abs(r))).sum())
        return (u, yn / Drg, v), -1 if stalled else bad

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
    def _native_setup(self):
        P, nv, no = self.P, self.nv, self.no
        sets = [(sl.start, f) for sl, f in self.blocks]
        self.nat = nat = Loop(self.Kg, self.Ktg, self.Hg, self.c, DualStep(sets, self.bud, self.mxg, self.Drg, self.Dr2), self.memory, RHO, 1.0,
                              self.inst.memo('gram kernels', (self.Kg,), dict))
        if self.bud.ng:                      # the projection onto the budget groups in the metric of the row weights
            nat.bud_w = (self.bud.idx, self.bud.vol)
        f = P['factors']
        parts = self.inst.memo('gram factored', (self.Kg, f['A'], f['Gd'], f['Gu'], f['vsel'], f['other']),
                               lambda: factored.pieces(P, self.bcol.get(), self.Dr, self.Dc, self.Kg.nnz))
        if parts is not None:
            nat.factored(*parts)
        self.H0.sum_duplicates()
        nat.kkt_setup(self.H0, self.Dcg, self.Drg, self.c0, [(0, P['fv'], True), (nv, P['fo'], True), (nv + no, self.blocks[2][1], False)],
                      self.bud, self.mxg)
        self.cnorm = float(abs(self.c0).max())

    def solve(self, maxit=20000, time_limit=3600.0, start=None):
        """start: the `state` of an earlier Result (used if it belongs to the same operator)"""
        t0 = time.time()
        if start is not None and start.get('operator') is not self.Kg:
            start = None
        if start is not None:
            self.omega = start['omega']
        device.trim()
        self._native_setup()
        _sync(); self.setup_time += time.time() - t0
        nat, gate, tol, q, m = self.nat, Gate(self.tol), self.tol, self.q, self.m
        t0 = time.time()
        s, prop = (cp.full(m, self.omega), self.w['prop']) if start is None else start['weights']
        self.w['prop'] = prop
        if start is not None and self.inst.gram_parts is not None and self.inst.gram_parts[0] is self.Kg:
            self.part = self.inst.gram_parts[1]          # the Gram matrices of the last solve: only changed rows are updated
        s = self.factor(s, self.omega, prop)
        lb, ub = cp.asarray(self.P['lb'] / self.Dc), cp.asarray(self.P['ub'] / self.Dc)
        u, y = cp.clip(cp.zeros(q) if start is None else start['u'], lb, ub), cp.zeros(m) if start is None else start['y'].copy()
        v = self.K(u)
        y0, v0 = y.copy(), v.copy()
        nat.point(u, y, v)
        k, e0, e_last, status = 0, np.inf, np.inf, 'ITER_LIMIT'
        fails, rejected = 0, None            # library tests failed with own residuals below tol; pieces of the last rejected polish
        last_polish = -CHECK
        if self.verbose:
            print('%s: q %d, rows %d (voxels %d, other %d, bounds %d), nnz(K) %d, omega %.2e' % (
                self.inst.name, q, m, self.nv, self.no, self.nb, self.Kg.nnz, self.omega), flush=True)
        for it in range(1, maxit + 1):
            nat.step()
            u, y, v = nat.ut, nat.yt, nat.vt
            check = it % CHECK == 0
            if check or k == 0:
                e = _norm(cp.sqrt(s) * (self.Drg * nat.z - v))       # the fixed-point residual in the metric of the step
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
                    dv, dy = _norm(_MOVE_V(s, v, v0)), _norm(_MOVE_Y(s, y, y0))
                    if 1e-16 < dv < 1e12 and 1e-16 < dy < 1e12:
                        self.omega *= float(np.exp(np.clip(0.5 * np.log(dy / dv), -np.log(10.0), np.log(10.0))))
                    if own <= BUDGET_TOL:
                        self.w['budget'] = True
                    new = self.new_weights(y, s)
                    if float(_MAX_LOG_RATIO(new, s)) > REFACTOR:
                        s = self.factor(new, self.omega, self.w['prop'])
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
        r.state = dict(operator=self.Kg, u=u.copy(), y=y.copy(), omega=self.omega, weights=(s, self.w['prop']))
        if self.inst.memo.keep:
            self.inst.gram_parts = (self.Kg, self.part)
        return r
