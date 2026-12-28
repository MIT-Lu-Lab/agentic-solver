"""Solve one instance and check the answer with RadOptLIB.     python examples/solve_one.py [rt-qp-0062]"""
import sys

import radoptlib

from radopt_gpu import Instance, solve

name = sys.argv[1] if len(sys.argv) > 1 else 'rt-qp-0062'
inst = Instance(name)                        # reads the file (downloads it if needed) and recovers the structure
print('%s: %d variables, %d rows  ->  %d core variables, %d expressions, %d budget groups' % (
    inst.name, inst.stats['n'], inst.stats['m'], inst.stats['q'], inst.stats['expressions'], inst.stats['budget_groups']))
result = solve(inst, tol=1e-8)
check = radoptlib.evaluate_solution(inst.problem, result.x, result.y, result.z_l, result.z_u, 1e-8)
print(result, '| accepted by RadOptLIB:', check['ok'])
