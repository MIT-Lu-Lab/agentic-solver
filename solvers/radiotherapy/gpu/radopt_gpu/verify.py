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

"""Postsolve and verification on the device: from a point of the structured form to the variables and multipliers of the
distributed QP

    minimize 1/2 x'Qx + q'x + c   subject to   G x <= h,   l <= x <= u

and the four residuals RadOptLIB judges a solution by (primal, dual, gap, dual infeasibility), with its own matrices.

  x          the core part is u; a slack takes the smallest value its rows allow
  y          a row of G is one side of a structured row: y_k = max(side_k ys_i, 0), ys in the subdifferential of the row
             function; the row that sums the slacks of a budget group gets the multiplier of the group
  z_l, z_u   the reduced cost Qx + q + G'y split by sign (zero where the bound is missing)

Nothing here depends on a tolerance: errors of a solver show up in the residuals.
"""
import cupy as cp
import cupyx.scipy.sparse as csp
import numpy as np
import scipy.sparse as sp

from . import device

KVEC = 16             # ranks of the voxel split done on the device
KINK = 1e-10          # a row is on a breakpoint when its prox point is within this relative distance of it

# a[idx] = max(a[idx], v) with repeated indices, in double precision (cupyx.scatter_max rounds to single)
_scatter_max = cp.ElementwiseKernel('int64 idx, float64 v', 'raw float64 a', '''
    unsigned long long* p = (unsigned long long*)&a[idx];
    unsigned long long old = *p, assumed;
    do {
        assumed = old;
        if (__longlong_as_double((long long)assumed) >= v) break;
        old = atomicCAS(p, assumed, (unsigned long long)__double_as_longlong(v));
    } while (assumed != old);''', 'scatter_max_f64')


class Checker:
    """the map between the two forms (problem p, structured form s and record rec of recovery.recover_structure)"""

    def __init__(self, p, s, rec):
        f = cp.asarray
        self.form = s
        self.n, self.m = len(p.q), len(p.h)
        G, Q = (device.problem_matrix(p, k) for k in 'GQ')    # the copies the structure recovery made
        self.G = csp.csr_matrix(sp.csr_matrix(p.G)) if G is None else G
        self.Q = csp.csr_matrix(sp.csr_matrix(p.Q)) if Q is None else Q
        self.Gt = self.G.T.tocsr()
        self.q, self.h, self.c0 = f(p.q), f(p.h), float(p.c)
        self.h_slack = f(rec['h_eff'])                        # the rows without the fixed columns
        fl, fu = np.isfinite(p.l), np.isfinite(p.u)
        self.fl, self.fu = f(fl), f(fu)
        self.l0, self.u0 = f(np.where(fl, p.l, 0.0)), f(np.where(fu, p.u, 0.0))
        x0 = np.where(fl, p.l, 0.0)
        x0[rec['fixed']] = rec['xfix']
        self.x0 = f(x0)
        self.linf = float(np.abs(p.l[fl]).max()) if fl.any() else 0.0
        self.uinf = float(np.abs(p.u[fu]).max()) if fu.any() else 0.0
        self.hinf, self.qinf = float(np.abs(p.h).max()), float(np.abs(p.q).max())
        rows = cp.repeat(cp.arange(self.n, dtype=self.Q.indices.dtype), cp.diff(self.Q.indptr))
        on = cp.flatnonzero(rows == self.Q.indices)
        self.qd = cp.zeros(self.n)
        cp.add.at(self.qd, self.Q.indices[on], self.Q.data[on])
        del rows, on
        qd = cp.asnumpy(self.qd)
        self.col_of_u = f(rec['ucols'])
        slack_of = rec['row_el']                              # the slack of a row of G, -1 for none
        coef = np.where(slack_of >= 0, rec['row_co'], 0.0)
        has = np.where(slack_of >= 0)[0]
        self.has, self.sj, self.scoef = f(has), f(slack_of[has]), f(coef[has])
        cur = qd[slack_of[has]] > 0
        self.cur_k, self.cur_j, self.cur_coef = f(has[cur]), f(slack_of[has][cur]), f(coef[has][cur])
        mt = np.where(rec['srow'] >= 0)[0]
        self.mt, self.srow, self.side = f(mt), f(rec['srow'][mt]), f(rec['side'][mt])
        # the rows that sum the slacks of a group
        groups = s['groups']
        self.ng = len(groups)
        if self.ng:
            hrow = -np.ones(self.n, np.int64); hrow[slack_of[has]] = has
            gid = np.concatenate([np.full(len(g['cols']), k) for k, g in enumerate(groups)])
            cols = np.concatenate([g['cols'] for g in groups]); vol = np.concatenate([g['coef'] for g in groups])
            hk = hrow[cols]
            ok = hk >= 0                     # else: a slack whose own row was redundant; it stays at its bound
            hk = np.maximum(hk, 0)
            span = np.where(np.isfinite(p.u[cols]), p.u[cols] - p.l[cols], 1.0)
            self.g_id, self.g_cols, self.g_vol, self.g_hk = f(gid), f(cols), f(vol), f(hk)
            self.g_slope, self.g_ok = f(np.where(ok, -coef[hk], 0.0)), f(ok.astype(np.float64))
            self.g_lo, self.g_hi = f(p.l[cols] + 1e-9 * span), f(np.where(np.isfinite(p.u[cols]), p.u[cols] - 1e-9 * span, np.inf))
            self.g_rows = f(np.array([g['row'] for g in groups], np.int64))

    # ---- multipliers of the structured rows from those of a solver with one row per voxel ----
    def attach(self, P):
        """prepares split() for the model P (model.assemble) of the first-order method"""
        s, f = self.form, cp.asarray
        fact = P['factors']
        vsel, other, Gd = fact['vsel'], fact['other'], fact['Gd']
        nv, no = P['nv'], P['no']
        m0 = Gd.shape[0]
        par = s['par']
        nd, nu = np.diff(Gd.indptr), np.diff(fact['Gu'].indptr)
        pv = np.zeros(m0, np.int64); pv[nd == 1] = Gd.indices[np.repeat(nd == 1, nd)]
        pg = np.ones(m0); pg[nd == 1] = Gd.data[np.repeat(nd == 1, nd)]
        vpos = -np.ones(s['n_vox'], np.int64); vpos[vsel] = np.arange(nv)
        inother = np.zeros(m0, bool); inother[other] = True
        skip = np.zeros(m0, bool)
        for kind, off, cnt in s['kinds']:
            if kind == 'bound':
                skip[off:off + cnt] = True
        tv = np.where(~inother & ~skip & (nd == 1) & (nu == 0) & (vpos[pv] >= 0))[0]
        vi = vpos[pv[tv]]
        o = np.argsort(vi, kind='stable')
        tv, vi = tv[o], vi[o]
        g = pg[tv]
        tu, tl, hi, lo = par['t_up'][tv], par['t_lo'][tv], par['hi'][tv], par['lo'][tv]
        au, bu, al, bl = par['a_up'][tv], par['b_up'][tv], par['a_lo'][tv], par['b_lo'][tv]
        hu = np.isfinite(tu) & ((au > 0) | (bu > 0)); hl = np.isfinite(tl) & ((al > 0) | (bl > 0))
        start = np.searchsorted(vi, np.arange(nv)); cnt = np.searchsorted(vi, np.arange(nv), side='right') - start
        S = dict(m0=m0, nv=nv, no=no, other=f(other), tv=f(tv), vi=f(vi), g=f(g), hu=f(hu), hl=f(hl), tu=f(np.where(hu, tu, 0.0)), tl=f(np.where(hl, tl, 0.0)),
                 hi=f(hi), lo=f(lo), au=f(au), bu=f(bu), al=f(al), bl=f(bl), start=f(start), cnt=f(cnt),
                 kmax=int(cnt.max()) if len(tv) else 0)
        # the rows of a voxel are filled in turn, one rank at a time on the device; an expression that very many rows
        # share (a function of one variable with thousands of hinges) finishes on the host
        S['kvec'] = min(S['kmax'], KVEC)
        S['rank_sets'] = [f(np.where(cnt > k)[0]) for k in range(S['kvec'])]
        S['tail'] = [(int(v), int(start[v] + KVEC), int(start[v] + cnt[v])) for v in np.where(cnt > KVEC)[0]]
        self.S = S

    def split(self, y_red, z_red):
        """ys (structured rows) from the multipliers y_red of the rows [voxels | other | ...] and the prox point z_red
        they belong to (y_red is in the subdifferential of the row functions at z_red).

        A voxel row carries every separable row function of the voxel: y_v = sum_i g_i ys_i over the rows r_i = g_i z_v.
        A row away from its breakpoints has one derivative there; the rest of y_v belongs to the rows that sit on a
        breakpoint (a linear hinge takes [0, a], an active bound [0, inf)), filled in turn."""
        S = self.S
        nv, no = S['nv'], S['no']
        ys = cp.zeros(S['m0'])
        ys[S['other']] = y_red[nv:nv + no]
        z = z_red[:nv]
        vi, g = S['vi'], S['g']
        r = g * z[vi]
        T = y_red[:nv]
        eu = cp.where(S['hu'], r - S['tu'], -1.0); el = cp.where(S['hl'], S['tl'] - r, -1.0)
        ku = S['hu'] & (abs(eu) <= KINK * (1.0 + abs(S['tu']))); kl = S['hl'] & (abs(el) <= KINK * (1.0 + abs(S['tl'])))
        fh, fl = cp.isfinite(S['hi']), cp.isfinite(S['lo'])       # (an infinite bound must not pass the test: inf <= inf)
        bh = fh & (abs(r - cp.where(fh, S['hi'], 0.0)) <= KINK * (1.0 + abs(cp.where(fh, S['hi'], 0.0))))
        bl = fl & (abs(r - cp.where(fl, S['lo'], 0.0)) <= KINK * (1.0 + abs(cp.where(fl, S['lo'], 0.0))))
        nat = cp.where((eu > 0) & ~ku, S['au'] + 2.0 * S['bu'] * eu, 0.0) - cp.where((el > 0) & ~kl, S['al'] + 2.0 * S['bl'] * el, 0.0)
        Ihi = cp.where(bh, cp.inf, cp.where(ku, S['au'], 0.0)); Ilo = cp.where(bl, -cp.inf, cp.where(kl, -S['al'], 0.0))
        rem = T - cp.bincount(vi, weights=g * nat, minlength=nv)
        val = nat.copy()
        for k in range(S['kvec']):
            vv = S['rank_sets'][k]
            i = S['start'][vv] + k
            inc = cp.clip(rem[vv] / g[i], Ilo[i], Ihi[i])
            rem[vv] -= g[i] * inc
            val[i] += inc
        for v, i0, i1 in S['tail']:
            gh, lo_, hi_, r_ = g[i0:i1].get(), Ilo[i0:i1].get(), Ihi[i0:i1].get(), float(rem[v])
            inc = np.zeros(i1 - i0)
            for j in np.where((lo_ < 0) | (hi_ > 0))[0]:      # only a row on a breakpoint can take a part
                if r_ == 0.0:
                    break
                inc[j] = min(max(r_ / gh[j], lo_[j]), hi_[j])
                r_ -= gh[j] * inc[j]
            val[i0:i1] += cp.asarray(inc)
            rem[v] = r_
        ys[S['tv']] = val
        return ys

    # ---- the library's residuals ----
    def point(self, u, ys):
        """(x, y, z_l, z_u) of the distributed QP from u and the multipliers ys of the structured rows"""
        return self._recover(u, ys)[:4]

    def _recover(self, u, ys):
        x = self.x0.copy()
        x[self.col_of_u] = u
        xc = cp.zeros(self.n); xc[self.col_of_u] = u
        v = self.G @ xc - self.h_slack
        _scatter_max(self.sj, v[self.has] / -self.scoef, x)
        y = cp.zeros(self.m)
        y[self.mt] = cp.maximum(self.side * ys[self.srow], 0.0)
        if self.cur_k.size:
            # a slack with its own curvature: s_j >= (|G_ij| y_i - q_j) / Q_jj keeps its bound multiplier nonnegative
            _scatter_max(self.cur_j, (-self.cur_coef * y[self.cur_k] - self.q[self.cur_j]) / self.qd[self.cur_j], x)
        if self.ng:
            lam = y[self.g_hk]
            xs = x[self.g_cols]
            inside = ((xs > self.g_lo) & (xs < self.g_hi)).astype(cp.float64) * self.g_ok
            num = cp.bincount(self.g_id, weights=self.g_vol * self.g_slope * lam * inside, minlength=self.ng)
            den = cp.bincount(self.g_id, weights=self.g_vol * self.g_vol * inside, minlength=self.ng)
            y[self.g_rows] = cp.where(den > 0, cp.maximum(num / cp.maximum(den, 1e-300), 0.0), 0.0)
        Qx, Gty = self.Q @ x, self.Gt @ y
        z = Qx + self.q + Gty
        return x, y, cp.where(self.fl, cp.maximum(z, 0.0), 0.0), cp.where(self.fu, cp.maximum(-z, 0.0), 0.0), z, Qx, Gty

    def residuals(self, u, ys):
        """objective, primal_res, dual_res, gap, dual_infeas (as radoptlib.evaluate_solution defines them) and their
        maximum `worst`"""
        amax = lambda a: float(abs(a).max()) if a.size else 0.0
        x, y, zl, zu, z, Qx, Gty = self._recover(u, ys)
        Gx = self.G @ x
        xq = float(x @ Qx)
        pobj = 0.5 * xq + float(self.q @ x) + self.c0
        dobj = -0.5 * xq - float(self.h @ y) + float(self.l0 @ zl) - float(self.u0 @ zu) + self.c0
        viol = max(float(cp.maximum(Gx - self.h, 0.0).max()), float(cp.where(self.fl, cp.maximum(self.l0 - x, 0.0), 0.0).max()),
                   float(cp.where(self.fu, cp.maximum(x - self.u0, 0.0), 0.0).max()))
        out = dict(objective=pobj, dual_objective=dobj,
                   primal_res=viol / (1.0 + max(amax(Gx), self.hinf, amax(x), self.linf, self.uinf)),
                   dual_res=amax(z - zl + zu) / (1.0 + max(amax(Qx), self.qinf, amax(Gty), amax(zl), amax(zu))),
                   gap=abs(pobj - dobj) / (1.0 + max(abs(pobj), abs(dobj))),
                   dual_infeas=0.0)          # y, z_l, z_u are nonnegative and zero at missing bounds by construction
        out['worst'] = max(out['primal_res'], out['dual_res'], out['gap'])
        return out


class Gate:
    """When a solver evaluates the library's residuals: from the moment its own residuals are within `first` times the
    tolerance; after a failed evaluation (worst residual = rho times the tolerance) once its own residuals have fallen by
    sqrt(rho), or after 1, 2, 4, ... (at most `cap`) further queries, whichever comes first."""

    def __init__(self, tol, first=10.0, cap=8):
        self.tol, self.next, self.calls, self.last = tol, first * tol, 0, None
        self.since, self.wait, self.cap = 0, 1, cap

    def due(self, own):
        if self.calls:
            self.since += 1
            if self.since >= self.wait:
                return True
        return own <= self.next

    def record(self, own, out):
        self.calls += 1; self.last = out
        worst = out['worst'] / self.tol
        if worst > 1.0:
            self.next = own / worst ** 0.5
            if self.since >= self.wait:
                self.wait = min(2 * self.wait, self.cap)
            self.since = 0
        return worst <= 1.0
