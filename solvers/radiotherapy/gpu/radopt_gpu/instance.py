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

"""A problem with everything the solvers share: the recovered structure, the assembled model and the checker."""
import copy
import time
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from . import device, loader
from .memo import Memo
from .model import assemble
from .recovery import recover_structure, set_separable
from .verify import Checker


@dataclass
class Result:
    """What a solver returns.  (x, y, z_l, z_u) is the primal-dual point of the distributed QP and can be passed to
    radoptlib.evaluate_solution; `residuals` holds the same four numbers as computed on the GPU."""
    status: str                  # OPTIMAL, ITER_LIMIT, TIME_LIMIT or NUMERICAL
    iterations: int
    objective: float
    residuals: dict
    x: np.ndarray
    y: np.ndarray
    z_l: np.ndarray
    z_u: np.ndarray
    solve_time: float            # seconds, from the first factorization to the stop
    setup_time: float            # seconds, preparation on the device
    info: dict = field(default_factory=dict)
    state: dict = field(default=None, repr=False)      # for a warm start

    def __repr__(self):
        r = self.residuals
        return ('Result(%s: objective %.10e, %d iterations, solve %.3f s, set-up %.3f s, primal %.1e, dual %.1e, gap %.1e)' % (
            self.status, self.objective, self.iterations, self.solve_time, self.setup_time, r['primal_res'], r['dual_res'], r['gap']))


class Instance:
    """problem: a RadOptLIB name ('rt-qp-0062'), the path of an .h5 file, or any object with the attributes Q, q, c, G, h,
    l, u of   minimize 1/2 x'Qx + q'x + c  subject to  G x <= h, l <= x <= u   (Q and G SciPy sparse, Q symmetric)

    reuse=True keeps the intermediate results of the set-up on the device, for `update` and repeated solves; it needs more
    device memory."""

    def __init__(self, problem, verbose=False, reuse=False):
        t = time.time()
        if isinstance(problem, (str, bytes)) or hasattr(problem, '__fspath__'):
            problem = loader.load(problem)
        self.problem = problem
        self.name = getattr(problem, 'name', 'problem')
        self.load_time = time.time() - t
        device.release()                     # the copies kept for an earlier instance
        t = time.time()
        self.memo = Memo(reuse)
        self.gram_parts = None               # (operator, Gram matrices) of the last solve, with reuse
        self.form, self.record = recover_structure(problem, verbose=verbose, memo=self.memo)
        device.trim()
        self.recovery_time = time.time() - t

    def update(self, q=None, h=None, l=None, u=None, c=None, separable=None):
        """Changes the data of the problem and keeps its matrices: other penalty weights (q), dose limits and thresholds (h,
        l, u), the constant c, and with separable = (columns, values) the diagonal entries of Q of variables that have no
        other entry in Q (quadratic penalty weights of slacks; these are written into problem.Q in place).  The structure
        is recovered again by the same rules; with Instance(..., reuse=True) everything that has not changed is reused."""
        t = time.time()
        p = copy.copy(self.problem)
        for k, v in (('q', q), ('h', h), ('l', l), ('u', u)):
            if v is not None:
                v = np.asarray(v, dtype=np.float64)
                if v.shape != getattr(p, k).shape:
                    raise ValueError('%s must have %d entries' % (k, getattr(p, k).size))
                setattr(p, k, v)
        if c is not None:
            p.c = float(c)
        if separable is not None:
            set_separable(p, np.asarray(separable[0], np.int64), np.asarray(separable[1], np.float64), self.memo)
        if not self.memo.keep:
            device.release()
        self.problem = p
        for k in ('model', 'checker'):
            self.__dict__.pop(k, None)
        self.form, self.record = recover_structure(p, memo=self.memo)
        self.recovery_time, self.load_time = time.time() - t, 0.0
        return self

    @property
    def stats(self):
        """sizes of the problem and of the recovered structure"""
        return self.record['stats']

    @cached_property
    def model(self):
        """the split form of the first-order method (model.assemble)"""
        P = assemble(self.form, self.memo)
        self.checker.attach(P)
        return P

    @cached_property
    def checker(self):
        return Checker(self.problem, self.form, self.record)

    def result(self, status, iterations, u, ys, solve_time, setup_time, info):
        """the Result of the point u with multipliers ys of the structured rows"""
        r = self.checker.residuals(u, ys)
        x, y, zl, zu = (a.get() for a in self.checker.point(u, ys))
        return Result(status=status, iterations=iterations, objective=r['objective'], residuals=r, x=x, y=y, z_l=zl, z_u=zu,
                      solve_time=solve_time, setup_time=setup_time, info=info)
