# Algorithm

The solver is a branch-and-bound method based on Dantzig-Wolfe decomposition. A unit is a power plant, and T is the number of periods.

## Problem

The model is the default deterministic model of UnitCommitment.jl (v0.4), so that objective values can be compared digit by digit:

- **Units:** convex piecewise-linear production cost, minimum up and down times, start-up cost that depends on the time offline, ramp limits that
  include the reserve (`q[t] <= x[t-1] + RU`, `q[t-1] <= x[t] + RD`, with `x` the output and `q` the output plus reserve, both above the
  minimum), start-up and shutdown limits, initial state, must-run.
- **System:** power balance with load curtailment at 1000 $/MW, spinning reserve as a hard requirement.
- **Network:** DC flows, also after the loss of a single line. Shift factors below 0.005 and outage factors below 0.001 are dropped, as in
  UnitCommitment.jl. Flow above a limit costs 5000 $/MW.

The solver stops at `(UB - LB) / UB <= 1e-4`, with constraints satisfied to 1e-6. `LB` is a Lagrangian bound computed from exact unit subproblems.
`UB` is the cost of a schedule that was rebuilt from the commitment and checked against the instance data. Neither depends on the accuracy of the
master LP.

## Decomposition

Once prices for power and reserve are given, the problem falls apart into one small problem per unit, which a dynamic program solves exactly. The
bound this gives equals the LP bound of the strongest formulation of every single unit (the convex hull of its schedules), and it is far cheaper to
compute than that LP. In most instances it is within 1e-3 of the optimum at the root. What remains comes from the interaction of units, and is what
the cuts and the search are for.

## Unit subproblem

For every start period the program carries the convex piecewise-linear function "cheapest cost so far, given the present output". A period with ramp
limits shifts its decreasing part to the left and its increasing part to the right, so the output is not discretized. A function is dropped if it is
dominated by one whose minimum up time has elapsed, or by one that started earlier, so only a few stay alive.

Reserve couples consecutive periods from both sides (`q <= min(x[t-1] + RU, x[t+1] + RD)`). The program prices the two sides separately, with a
split `theta` of the reserve price. Any split gives a valid lower bound, and the root improves the splits by a few iterations. Where the difference
matters, the subproblem is solved exactly: cutting planes find the best split, which maximizes a concave piecewise-linear function, and branching
inside the unit problem closes what is left.

## Master LP

The master problem is solved by a primal simplex method with generalized upper bounds. Every unit contributes one convexity row, handled implicitly,
so the working basis has the size of the linking rows only: 2T plus cuts and line limits.

The multipliers are kept in a trust box around the best known ones. The box also makes the master feasible from the start and after every change, so
the same basis survives new columns, rows, branching decisions and dives. If the box rules out prices that the curtailment or overflow variables ask
for, the LP is unbounded, and the rows of the ray tell where to widen it.

Because of the box, the violation of a row has one price in one direction and another price in the other. A slack that reaches zero therefore need not
leave the basis: it goes on as the slack of the other direction, as long as the entering variable still pays. This piecewise-linear ratio test avoids
many pivots that would only exchange one slack for another.

Columns are stored as sparse differences to a reference column of the unit, and only those columns of the inverse that belong to binding rows are
stored.

## Line limits

The root loop adds violated limits in small numbers and drops those that stay idle. The check covers all lines, periods and outages with sparse
factors, and recomputes only the flows from buses with units. An integral node is never branched on while it violates a limit: no branching could
raise its bound then.

## Cuts

The cuts come from mixed-integer rounding on aggregated rows of one period: power balance, committed capacity (load plus reserve) and congested
lines. The coefficients distinguish what a unit is doing (off, j-th period after a start, j-th last before a stop, otherwise on), because its output
has a different bound in each state. This is stronger than cuts in the commitment variables alone. The cuts hold for all schedules, and the dynamic
program of the unit can price them exactly.

Rounding is then repeated on combinations: a cut with a high multiplier plus a multiple of the power balance, chosen so that the output of some unit
that is free to move drops out.

The cut loop alternates between a round of cuts and a few iterations of the master. It ends when the bound rises more slowly than the tree search
would raise it.

## Search

- **Branching** is on the state of a unit in a period, or on the number of units that run in a period. Identical units are branched on as a group
  (orbital branching). Pseudo-costs, initialized by partial solves, choose the candidates.
- **Reduced costs** fix variables in the root and in every node.
- **Good schedules** come from dives (rounding with re-solves), a local search that re-optimizes one unit at a time against a merit order, and a
  neighborhood search that frees a time window of the best schedule. With a congested network, the local search works with unit costs that contain
  the prices of the line limits.
- **Infeasibility.** A node, or the whole instance, is infeasible once its bound exceeds what any feasible schedule could cost. Prices are capped,
  and every bound is reduced by an estimate of its rounding error.

## Parallelism

The threads share a queue of open nodes, best bound first, and each of them follows one branch down. As long as there is no solution, every second
thread takes the deepest open node instead. Threads without a node join the strong branching of others.

During the cut loop, some threads improve the bound and the others look for schedules. Without a network, up to three threads already run local
searches while the root relaxation is being solved, and many instances with a few hundred units end before it has converged. If the unit problems
dominate, as in the FERC instances, all threads work on one task at a time until the cut loop has ended.

Runs are not deterministic, because threads exchange bounds and solutions as they find them. The gap and the feasibility of the result are guaranteed
in every run, but the time and the solution found vary.

## Known limits

- **Few units** (10 to 20): the root gap is 0.2 to 1.5%, because rounding one unit up or down matters. The advantage over Gurobi is small or gone.
- **Long horizons with few units** (168 hours, 36 to 58 units): the cut loop adds up to 900 rows, and 99% of the time goes into the master LP.
- **Large congested networks** (6470rte, 9241pegase): the root relaxation takes 61 to 205 s, for the same reason. After an hour the gap is
  0.1 to 0.4%.
- **Bounds that the cuts do not lift** (FERC 2015-10-01 with high wind): more nodes help little. One of three runs gets there
  within an hour, while Gurobi needs 320 s.
- **Reserve that can barely be met:** the heuristics are made for instances with many feasible schedules. If hardly any exist, only the tree search
  finds out, and it can reach the time limit without a solution, even for a few units.
