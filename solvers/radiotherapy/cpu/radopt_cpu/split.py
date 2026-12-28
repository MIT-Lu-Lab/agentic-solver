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

"""The scaled split form as native arrays, its products, the prox of all rows, and the way
back to the original variables."""
import numpy as np

from .native import lib, ptr


class _Budget:
    """groups {r <= cap, sum vol (r - t)_+ <= L}, their rows end to end"""

    def __init__(self, groups, offset):
        self.ng = len(groups)
        size = [g['rows'].stop - g['rows'].start for g in groups]
        cat = lambda v, t=np.float64: np.concatenate(v).astype(t) if v else np.zeros(0, t)
        self.ptr = np.concatenate([[0], np.cumsum(size)]).astype(np.int64)
        self.gid = np.repeat(np.arange(self.ng), size)
        self.idx = cat([np.arange(g['rows'].start, g['rows'].stop) + offset for g in groups], np.int64)
        self.vol = cat([np.asarray(g['vol'], float) for g in groups])
        self.t, self.cap = (cat([np.full(n, g[k], float) for n, g in zip(size, groups)]) for k in ('t', 'cap'))
        self.L = np.array([g['L'] for g in groups], float)
        self.lam = np.zeros(max(self.ng, 1))


class _MaxGroup:
    """groups f(r) = c max(0, max_i s_i (r_i - b_i))"""

    def __init__(self, groups):
        self.ng = len(groups)
        size = [len(g['idx']) for g in groups]
        cat = lambda k, t=np.float64: np.concatenate([g[k] for g in groups]).astype(t) if groups else np.zeros(0, t)
        self.ptr = np.concatenate([[0], np.cumsum(size)]).astype(np.int64)
        self.gid = np.repeat(np.arange(self.ng), size)
        self.idx, self.s, self.b = cat('idx', np.int64), cat('s'), cat('b')
        self.c = np.array([g['c'] for g in groups], float)
        self.var = np.array([g['j'] for g in groups], np.int64)
        self.th = np.zeros(max(self.ng, 1))

    def excess(self, r):
        e = np.zeros(self.ng)
        np.maximum.at(e, self.gid, self.s * (r - self.b))
        return e


class Split:
    """Base of a solver with the attributes P (the model), q, m, nv, Dr, Dc, Dr2, c (scaled) and checker"""
    h = None

    def native(self, A, T, H, f, memory, rho):
        """the native arrays of the scaled operator T [A; I], the scaled H and the row functions f"""
        L, P = lib(), self.P
        self.bud, self.mxg = b, g = _Budget(P['groups'], self.nv), _MaxGroup(P['maxg'])
        self.h = L.ra_loop_new(self.q, self.m, A.shape[0], memory, rho)
        self.keep = [A, A.transpose()[0], T, T.transpose()[0], H]
        for k, M in enumerate(self.keep):
            L.ra_loop_matrix(self.h, k, *M.shape, *M.args())
        self.tables = [self.c, self.Dr, self.Dr2, *(np.ascontiguousarray(f[k]) for k in ('ptr', 't', 'G', 'S', 'lo', 'hi'))]
        self.lam_step, self.th_step = np.zeros(max(b.ng, 1)), np.zeros(max(g.ng, 1))        # multipliers of the groups in the iteration
        L.ra_loop_data(self.h, *(ptr(a) for a in self.tables), b.ng, *(ptr(a) for a in (b.ptr, b.idx, b.vol, b.t, b.cap, b.L, self.lam_step)),
                       g.ng, *(ptr(a) for a in (g.ptr, g.idx, g.s, g.b, g.c, self.th_step)))

    def __del__(self):
        if getattr(self, 'h', None):
            lib().ra_loop_free(self.h); self.h = None

    # ---- products in scaled units ----
    def K(self, x):
        x = np.ascontiguousarray(x); y = np.empty(self.m); lib().ra_K(self.h, ptr(x), ptr(y)); return y

    def Kt(self, y):
        y = np.ascontiguousarray(y); x = np.empty(self.q); lib().ra_Kt(self.h, ptr(y), ptr(x)); return x

    def H(self, x):
        x = np.ascontiguousarray(x); y = np.empty(self.q); lib().ra_H(self.h, ptr(x), ptr(y)); return y

    # ---- points ----
    def prox(self, w, curvature=False):
        """argmin f(r) + 1/2 |r - w|^2 in the original row units, and the curvature of f there (-1 at a kink)"""
        w = np.ascontiguousarray(w); z, cv = np.empty(self.m), np.empty(self.m) if curvature else None
        lib().ra_loop_prox(self.h, ptr(w), ptr(self.bud.lam), ptr(self.mxg.th), ptr(z), ptr(cv))
        return (z, cv) if curvature else z

    def original(self, u, y, v):
        """(u, multipliers of the structured rows) in original units: the multipliers are taken in the subdifferential of
        the row functions at the prox point, the slacks of max-type goals at their smallest value"""
        uo, r = u * self.Dc, v / self.Dr
        w = r + y * self.Dr
        z = self.prox(w)
        if self.mxg.ng:
            uo[self.mxg.var] = self.mxg.excess(r[self.mxg.idx])
        return uo, self.checker.split(w - z, z)

    def official(self, u, y, v):
        return self.checker.residuals(*self.original(u, y, v))
