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

"""Command line:  python -m radopt_cpu rt-qp-0062 [--threads 16] [--tol 1e-8] [--output solution.npz]"""
import argparse
import json
import sys

import numpy as np


def main(argv=None):
    from . import Instance, native, solve
    ap = argparse.ArgumentParser(prog='radopt_cpu', description='Structure-exploiting CPU solver for the RadOptLIB VMAT QPs.')
    ap.add_argument('problem', help='a RadOptLIB name (rt-qp-0062) or the path of an .h5 file')
    ap.add_argument('--threads', type=int, default=None, help='default: OMP_NUM_THREADS, else the physical cores of one socket')
    ap.add_argument('--tol', type=float, default=1e-8, help="relative tolerance of the library's four residuals (default 1e-8)")
    ap.add_argument('--max-iterations', type=int, default=20000)
    ap.add_argument('--time-limit', type=float, default=3600.0, help='seconds, for the solve (default 3600)')
    ap.add_argument('--repeat', type=int, default=1, help='solve this many times')
    ap.add_argument('--output', help='write x, y, z_l, z_u and the summary to this .npz file')
    ap.add_argument('--quiet', action='store_true', help='print the summary only')
    a = ap.parse_args(argv)
    if a.threads:
        native.set_threads(a.threads)
    inst = Instance(a.problem, verbose=not a.quiet)
    for _ in range(a.repeat):
        r = solve(inst, a.tol, a.max_iterations, a.time_limit, verbose=not a.quiet)
    import radoptlib
    ev = radoptlib.evaluate_solution(inst.problem, r.x, r.y, r.z_l, r.z_u, a.tol)
    summary = dict(problem=inst.name, threads=native.threads(), blas=native.BLAS.name, status=r.status, accepted_by_radoptlib=bool(ev['ok']), objective=r.objective, iterations=r.iterations,
                   residuals={k: float(ev[k]) for k in ('primal_res', 'dual_res', 'gap', 'dual_infeas')},
                   seconds=dict(load=inst.load_time, recovery=inst.recovery_time, setup=r.setup_time, solve=r.solve_time), core_variables=inst.stats['q'], info=r.info)
    print(json.dumps(summary, indent=2))
    if a.output:
        np.savez_compressed(a.output, x=r.x, y=r.y, z_l=r.z_l, z_u=r.z_u, summary=json.dumps(summary))
    return 0 if r.status == 'OPTIMAL' and ev['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
