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

"""The structured form of a problem and the model the solver iterates on, found by the native code (structure.cpp, which explains
the rules).  This module calls it and hands over its results as arrays."""
import ctypes
import time

import numpy as np

from .native import lib, ptr

_TYPES = dict(d=np.float64, l=np.int64, i=np.int32, b=np.int8)
_HINGES = ('lo', 'hi', 't_up', 'a_up', 'b_up', 't_lo', 'a_lo', 'b_lo')
_STATS = ('fixed', 'rows_dropped', 'slack_rows_bound', 'slacks', 'slacks_two_rows', 'budget_vars', 'budget_groups', 'equations', 'rows_merged', 'aux', 'primary', 'q',
          'expressions', 'rows', 'bounds', 'nnzA', 'spans')


class Structure:
    def __init__(self, matrices):
        """matrices: the native object with the matrices of the problem; it must live as long as this one"""
        self.h = lib().ra_structure_new(matrices)

    def __del__(self):
        if getattr(self, 'h', None):
            lib().ra_structure_free(self.h); self.h = None

    def __getitem__(self, name):
        """a result of the last call, copied"""
        at, n = ctypes.c_void_p(), ctypes.c_int64()
        t = lib().ra_structure_array(self.h, name.encode(), ctypes.byref(at), ctypes.byref(n))
        if not t:
            raise KeyError(name)
        a = np.empty(n.value, _TYPES[chr(t)])
        if n.value:
            ctypes.memmove(a.ctypes.data, at, a.nbytes)
        return a

    def recover(self, p, verbose=False):
        """The structured form s of the problem p,

            minimize_{lb <= u <= ub}  1/2 u'Hu + c'u + sum_i f_i(r_i) + groups,      r = Gd (A u) + Gu u,

        without A and H, and the record of the transformations for the way back (verify.py)"""
        t0 = time.time()
        q, h, l, u = (np.ascontiguousarray(v, np.float64) for v in (p.q, p.h, p.l, p.u))
        why = lib().ra_structure_recover(self.h, ptr(q), ptr(h), ptr(l), ptr(u), float(getattr(p, 'c', 0.0)))
        if why:
            raise ValueError(why.decode())
        at, off = self['g_ptr'], self['g_off']
        cols, coef, vol = self['g_cols'], self['g_coef'], self['g_vol']
        s = dict(c=self['c'], par={k: self[k] for k in _HINGES}, const=float(self['numbers'][0]),
                 gd=(self['gd_col'], self['gd_val']),        # per structured row its row of A (-1: none) and the factor
                 Gu=(self['Gu_p'], self['Gu_i'], self['Gu_v']),
                 a=(self['a_ptr'], self['a_row'], self['a_sign'], self['a_map']),  # A by rows of G
                 groups=dict(ptr=at, first=off, row=self['g_row'], cols=cols, coef=coef, vol=vol, t=self['g_t'], cap=self['g_cap'], L=self['g_L']),
                 spans={k: self['sp_' + k] for k in ('ptr', 's', 'b', 'c', 'least', 'most')})
        stats = dict(zip(_STATS, self['stats'].tolist()), n=len(q), m=len(h))
        s.update(q=stats['q'], n_vox=len(s['a'][1]), n_bounds=stats['bounds'])
        rec = {k: self[k] for k in ('ucols', 'fixed', 'xfix', 'h_eff', 'srow', 'side', 'row_el', 'row_co', 'kind')}
        rec['levels'] = {k: self['lv_' + k] for k in ('ptr', 'up', 'dn', 'co', 'hi', 'lo', 'row', 'c')}
        rec['stats'] = stats
        stats.update(dense_gb=8.0 * s['q'] ** 2 / 1e9, t_structure=time.time() - t0)
        if verbose:
            print('structure: %(n)d variables, %(m)d rows -> %(q)d variables (%(primary)d + %(aux)d kept); fixed %(fixed)d, slacks %(slacks)d (%(slacks_two_rows)d in two rows), '
                  'budget variables %(budget_vars)d in %(budget_groups)d groups; rows dropped %(rows_dropped)d; %(expressions)d expressions for %(rows)d rows; '
                  'dense %(dense_gb).2f GB' % stats, flush=True)
        return s, rec

    def model(self, s, hp):
        """The split form  min 1/2 u'Hu + c'u + sum_i f_i((K u)_i) + groups,  lb <= u <= ub,  of the form s, the last one recovered: one row of
        K per row of A ("voxel") in vsel, holding the sum of the functions of its rows, then the rows `other`, then the bounds of u (bcol).
        K = T [A[vref]; I]: a row of K is a multiple of a row of the dose matrix A plus a few entries on u, and several rows share one row
        of A; K itself would have up to four times the entries of A.  hp: the row pointer of H"""
        hp = np.ascontiguousarray(hp, np.int64)
        why = lib().ra_structure_model(self.h, ptr(hp))
        if why:
            raise ValueError(why.decode())
        nv, no, nb, _ = self['m_sizes'].tolist()
        g = s['groups']
        return dict(nv=nv, no=no, nb=nb, q=s['q'], c=self['m_c'], lb=self['lb'], ub=self['ub'], const=float(self['m_numbers'][0]), bcol=self['bcol'],
                    vsel=self['vsel'], other=self['other'], vref=self['vref'], T=(self['T_p'], self['T_i'], self['T_v']),
                    f=dict(n=nv + no + nb, hinges=tuple(self[k] for k in ('f_hrow', 'f_hs', 'f_ht', 'f_ha', 'f_hb')), **{k: self['f_' + k] for k in ('ptr', 't', 'G', 'S', 'lo', 'hi')}),
                    budget=dict(ptr=g['ptr'], start=self['grp_start'], stop=self['grp_stop'], vol=g['vol'], t=g['t'], cap=g['cap'], L=g['L']),
                    maxg=dict(ptr=self['mg_ptr'], idx=self['mg_idx'], s=self['mg_s'], b=self['mg_b'], c=self['mg_c'], var=self['mg_j']),
                    span=dict(s['spans'], start=self['sp_start']),
                    voxel=(self['voxel_ptr'], self['voxel_rows']))              # the structured rows of every row vsel[k] of A
