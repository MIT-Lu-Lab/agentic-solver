"""Re-solving a plan with other penalty weights: the structure, the scaling and the clusters are kept, and the solve starts
from the previous solution.          python examples/replan.py [rt-qp-0058]"""
import sys
import time

import numpy as np

from radopt_cpu import Instance, solve

inst = Instance(sys.argv[1] if len(sys.argv) > 1 else 'rt-qp-0058', reuse=True)
result = solve(inst)
print('first solve ', result)
rng = np.random.default_rng(0)
penalized = np.flatnonzero((inst.record['kind'] == 1) & (inst.problem.q > 0))      # slacks with a linear penalty weight
for k in range(5):
    q = inst.problem.q.copy()
    q[penalized] *= rng.uniform(0.9, 1.1, len(penalized))
    t = time.time()
    inst.update(q=q)
    result = solve(inst, warm_start=result)
    print('replan %d: %.2f s  ' % (k + 1, time.time() - t), result)
