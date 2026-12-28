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

"""A structure-exploiting CPU solver for the VMAT treatment-planning QPs of RadOptLIB.

    from radopt_cpu import solve
    result = solve('rt-qp-0062', tol=1e-8)
"""
from .instance import Instance, Result

__version__ = '1.0.0'
__all__ = ['solve', 'Instance', 'Result']


def solve(problem, tol=1e-8, max_iterations=20000, time_limit=3600.0, verbose=False, warm_start=None):
    """Solves a problem to the relative tolerance tol in RadOptLIB's four residuals and returns a Result.

    problem         an Instance, or anything Instance accepts: a RadOptLIB name, the path of an .h5 file, a Problem.
                    Pass an Instance to solve the same problem more than once without repeating the set-up.
    warm_start      an earlier Result of the same Instance, for instance before Instance.update"""
    from .gram_pdhg import GramPDHG
    inst = problem if isinstance(problem, Instance) else Instance(problem, verbose=verbose)
    return GramPDHG(inst, tol, verbose=verbose).solve(max_iterations, time_limit, None if warm_start is None else warm_start.state)
