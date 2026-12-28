"""Solve many instances in one process and write one CSV line per solve.

    python examples/run_library.py --threads 16 --tol 1e-8 --repeat 3 --output results.csv rt-qp-0062 rt-qp-0064
    python examples/run_library.py --output results.csv all          (all 142 instances; the files are large)"""
import argparse
import csv

import radoptlib

from radopt_cpu import Instance, native, solve

FIELDS = ('problem', 'threads', 'blas', 'tol', 'repeat', 'status', 'accepted', 'iterations', 'factorizations', 'double', 'polish', 'objective', 'primal_res', 'dual_res', 'gap',
          'load_s', 'recovery_s', 'setup_s', 'solve_s', 'core_variables')

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('problems', nargs='+')
ap.add_argument('--threads', type=int, default=None)
ap.add_argument('--tol', type=float, default=1e-8)
ap.add_argument('--repeat', type=int, default=1)
ap.add_argument('--time-limit', type=float, default=3600.0)
ap.add_argument('--output', default='results.csv')
a = ap.parse_args()
names = ['rt-qp-%04d' % k for k in range(1, 143)] if a.problems == ['all'] else a.problems
if a.threads:
    native.set_threads(a.threads)
threads = native.threads()
with open(a.output, 'w', newline='') as f:
    out = csv.DictWriter(f, FIELDS)
    out.writeheader()
    for name in names:
        inst = Instance(name)
        for k in range(a.repeat):
            r = solve(inst, a.tol, time_limit=a.time_limit)
            ev = radoptlib.evaluate_solution(inst.problem, r.x, r.y, r.z_l, r.z_u, a.tol)
            out.writerow(dict(problem=name, threads=threads, blas=native.BLAS.name, tol=a.tol, repeat=k, status=r.status, accepted=bool(ev['ok']),
                              iterations=r.iterations, factorizations=r.info.get('factorizations', 0), double=r.info.get('double', 0), polish=r.info.get('polish', 0), objective='%.12e' % r.objective, primal_res='%.2e' % ev['primal_res'],
                              dual_res='%.2e' % ev['dual_res'], gap='%.2e' % ev['gap'], load_s='%.3f' % inst.load_time, recovery_s='%.3f' % inst.recovery_time,
                              setup_s='%.3f' % r.setup_time, solve_s='%.4f' % r.solve_time, core_variables=inst.stats['q']))
            f.flush()
            print('%s %-10s accepted %-5s %6d iterations  set-up %.3f s  solve %.3f s' % (name, r.status, bool(ev['ok']), r.iterations, r.setup_time, r.solve_time), flush=True)
        del inst
