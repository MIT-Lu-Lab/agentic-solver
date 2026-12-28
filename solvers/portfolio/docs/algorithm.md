# Algorithm

Two methods share one interface and one stopping test:

- `src/aps.cpp`: a primal-dual interior-point method (Mehrotra predictor-corrector) in which the Newton system is
  solved through the structure of the problem instead of a general sparse factorization. It handles everything.
- `src/dual.cpp`: a Newton method on the dual, for a single free period with risk (T = 1, no target, κD > 0). It is
  about 7 times faster there and can start from the multipliers of a similar problem. If it does not reach the
  tolerances, the interior-point method takes over.

Everything up to "Dual Newton method" describes the interior-point method.

## Problem

For periods t = 1..T, with `w_0` given and optionally `w_T = w_target`:

    min  Σ_t { -α'w_t + κ w_t'(X Σ X' + D) w_t + Σ_i [ s_it |Δ_it| + c_it |Δ_it|^b ] },   Δ_t = w_t - w_{t-1}
    s.t. ‖w_t‖₁ ≤ g,   lb ≤ B'w_t ≤ ub,   B = [1 X]

κ = λ_risk·gmv, and s, c already contain λ_bo and λ_impact. The single-period model is T = 1 without a target.

## Reformulation

- `w_t = a_t - b_t`, `Δ_t = p_t - q_t` with `a, b, p, q ≥ 0`, so |w| = a + b and |Δ| = p + q at the optimum.
- `r_t = B'w_t ∈ R^7` carries the exposure bounds and the factor risk `κ u'Σu`.
- `p^b` stays in the objective as a smooth convex term; there are no power cones. For 1 < b ≤ 2 its third
  derivative is bounded by a constant times its second derivative over p, so it is compatible with the
  logarithmic barrier and Newton's method behaves as it does for a QP.

Multipliers: π for the trade definition, y for `r = B'w`, θ for the gross bound, z for the sign constraints.

## Newton step

Eliminating everything local to a stock leaves, for each stock i, a symmetric tridiagonal matrix over time

    H_i = diag(2κD_i + K_it) + (trade terms G_it on consecutive differences)

and the only coupling between stocks is through `C_it = (1, X_i, σ_it)`, i.e. 8 multipliers `(dy_t, dθ_t)` per
period, where σ_it ∈ (-1, 1) is a smoothed sign of w_it. The multipliers solve a dense SPD system of order 8N,
N being the number of free periods:

    [ Σ_i C_i H_i⁻¹ C_i' + diag ] dη = rhs

| Step | Cost per iteration |
|---|---|
| local elimination, tridiagonal factor and solves | O(nT) |
| Schur complement | O(n T² 8²/4) |
| dense Cholesky | O((8T)³/3), independent of n |

Numerical details that matter:

- The pivots of H_i are computed as sums of positive terms (`e_{t+1} = k_{t+1} + G_{t+1} e_t / (e_t + G_{t+1})`),
  so nothing cancels when G grows without bound for stocks that do not trade. Entries of H_i⁻¹ are products and
  sums of positive numbers as well.
- `da`, `db` (and `dp`, `dq`) are recovered from their difference and weighted sum rather than from the
  multipliers, which avoids dividing small residuals by tiny scalings.

## Starting point

w = 0 with a = b using 80% of the gross bound, trades p - q absorbing w_0 and the target, θ slightly above
max|α|, and the remaining multipliers from stationarity. This is dual feasible, and primal feasible except for
exposure bounds that have 0 on their boundary or outside. On the T = 10 instances it needs about 21 iterations,
against 31 for a strictly feasible path from w_0 to the target: that path is badly centered.

## Termination

The stopping test does not use IPM residuals. At a candidate iterate the solver evaluates

- the true objective and constraint violation of `w = a - b`, and
- the Lagrangian dual function at (y, θ, π), which separates into one-dimensional problems with closed-form
  minimizers. It is a valid lower bound for any multipliers with θ ≥ 0, whether or not the iteration has converged.

It stops when `violation ≤ 1e-8 (1 + max|bound|)` and `|pobj - dobj| ≤ 1e-8 max(1, min(|pobj|, |dobj|))`. These are
the forms and default values of MOSEK's conic interior-point tolerances (`MSK_DPAR_INTPNT_CO_TOL_*` = 1e-8).

## Dual Newton method (single period)

With multipliers y for `r = B'w` and θ ≥ 0 for the gross bound, the Lagrangian separates over the stocks, so the
dual function has only 8 variables:

    d(y, θ) = Σ_i min_w φ_i(w) + min_{lb ≤ r ≤ ub} (κ u'Σu - y'r) - θ g
    φ_i(w)  = κD_i w² - (α_i - B_i'y) w + s_i |w - w0_i| + c_i |w - w0_i|^b + θ |w|

Each φ_i is strongly convex, and its minimizer is one of: stay at w0, sell everything (w = 0), or trade an amount x > 0
with `2κD x + bc x^(b-1) = R`. That equation has a closed form for b = 1.5 and 2; otherwise Newton's method in
q = x^(b-1) converges monotonically. At the solution only about 15 of 4,000 stocks fall in the last case, so
the root is computed for those alone, and one evaluation of d costs little more than one product B y.

d is concave with gradient `(B'w - r, ‖w‖₁ - g)` and piecewise smooth, with Hessian `-Σ h_i C_i C_i'` over the stocks in
the last case (h_i = 1/φ_i''). Each iteration

1. solves the 8-variable Newton model with the terms in r and θ ≥ 0 kept exactly, by an active-set loop,
2. halves the step until d does not decrease.

The Hessian gets a multiple of the identity proportional to the current residual, because far from the solution few
stocks contribute and it can be singular. A cold start uses y = 0 and bisects θ until ‖w‖₁ ≈ g.

Convergence at the end is quadratic. It takes 5 to 12 iterations on the market data with default parameters and up to
about 35 when the impact is very small.

The reported bound does not assume that the inner minimizations are exact. For any subgradient e of φ_i at the
computed w, strong convexity gives `min φ_i ≥ φ_i(w) - e² / (4κD_i)`, and the bound sums these. Two details matter:

- The bound uses the trade x before it is added to w0. For b close to 1 the optimal x can be far below the rounding
  error of w0 (1e-50, say), while its marginal cost x^(b-1) is not small.
- `std::pow` is used here; the vectorized pow serves only the iterations.

Unlike the interior-point method, whose iterates satisfy the constraints strictly, this method approaches the
constraints from outside: the returned w can violate them by up to a tenth of the feasibility tolerance.

## Parallelism and memory

The dual method runs on one thread: a solve takes half a millisecond. This section is about the interior-point method.

Stocks are grouped in chunks of 64 (SIMD length and cache block), and chunks in at most 32 groups. Each pass over
the stocks runs the groups on a small fork-join pool (`src/pool.h`); partial sums are reduced in group order, so
results are bitwise identical for any number of threads. All arrays of a chunk are contiguous and first touched
by the thread that works on them.

The pool replaces OpenMP because a solve consists of about a hundred regions of 10 to 100 microseconds. An OpenMP
region waits for every thread, so a single thread that is not scheduled stalls the solve; we measured spikes above
one second on solves of a few milliseconds. In the pool

- a thread's share is taken over by others only after they have waited as long as their own share took,
- waiting threads yield, and
- a worker that finds itself on the same core as a teammate moves to a free one.
