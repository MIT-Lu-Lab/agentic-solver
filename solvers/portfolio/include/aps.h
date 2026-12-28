/*
Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

/* Structured interior-point solver for single- and multi-period portfolio
 * optimization. C API; see docs/algorithm.md for the method.
 *
 *   min  sum_t { -alpha'w_t + kappa * w_t'(X Sigma X' + diag(D)) w_t
 *                + sum_i [ spread_it |w_it - w_i,t-1| + impact_it |w_it - w_i,t-1|^b ] }
 *   s.t. ||w_t||_1 <= gross,   lb <= [1 X]'w_t <= ub     for every free period t
 *        w_0 given,  and w_T = w_target when w_target != NULL
 *
 * Matrices are column-major: X is n x nf, spread/impact are n x T, w is n x T.
 */
#ifndef APS_H
#define APS_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int n, T, nf;
    double kappa;          /* lambda_risk * gmv */
    double b;              /* impact exponent, 1 < b <= 2 */
    double gross;          /* bound on ||w_t||_1 */
    const double *alpha;   /* n */
    const double *D;       /* n, residual variances, >= 0 */
    const double *X;       /* n x nf */
    const double *Sigma;   /* nf x nf, symmetric positive definite */
    const double *spread;  /* n x T, already multiplied by lambda_bo, >= 0 */
    const double *impact;  /* n x T, already multiplied by lambda_impact, >= 0 */
    const double *w0;      /* n */
    const double *w_target;/* n, or NULL for a free final period */
    const double *lb, *ub; /* 1 + nf: net exposure, then factor exposures */
} aps_problem;

typedef struct {
    double tol_feas;       /* primal violation, relative to 1 + max|bound| */
    double tol_gap;        /* |pobj - dobj| <= tol_gap * max(1, min(|pobj|, |dobj|)) */
    int max_iter;
    int threads;           /* <= 0: chosen from the problem size, at most the available cores */
    int verbose;
    int method;            /* APS_AUTO, or APS_IPM to always use the interior-point method */
} aps_options;

/* The dual Newton method handles one free period (T = 1, no target) with kappa * D > 0. APS_AUTO
 * uses it there and falls back to the interior-point method if it does not reach the tolerances. */
enum { APS_AUTO = 0, APS_IPM = 1, APS_DUAL_NEWTON = 2 };

/* Infeasible exposure bounds are not detected as such: they end in MAX_ITER or NUMERICAL with a
 * large viol. INVALID: malformed data, or a target that violates the constraints; w is untouched. */
enum { APS_OPTIMAL = 0, APS_MAX_ITER = 1, APS_NUMERICAL = 2, APS_INVALID = 3 };

typedef struct {
    int status, iterations;
    double pobj;           /* objective of the returned w (minimization form) */
    double dobj;           /* rigorous Lagrangian lower bound */
    double viol;           /* largest absolute constraint violation of the returned w */
    double solve_time;     /* seconds, whole call including setup */
    int method;            /* method that produced w: APS_IPM or APS_DUAL_NEWTON */
} aps_result;

void aps_default_options(aps_options *opt);
int aps_solve(const aps_problem *prob, const aps_options *opt, double *w, aps_result *res);

/* As aps_solve, starting from the multipliers of a similar problem. dual holds nf + 2 values (net,
 * factors, gross). Zeros mean a cold start, so a sequence of problems can pass one array, zeroed
 * once, to every call. On return: the multipliers of this problem, or zeros if the dual Newton
 * method did not produce the solution. A bad starting point costs time, never correctness. */
int aps_solve_warm(const aps_problem *prob, const aps_options *opt, double *dual, double *w, aps_result *res);

#ifdef __cplusplus
}
#endif
#endif
