# Warm starts: sequences of similar single-period problems on one date, one thread, solved cold and warm.
#   julia bench/warm.jl <csv> <repetitions> [date]
include(joinpath(@__DIR__, "..", "julia", "APS.jl"))
using .APS, CSV, DataFrames, Printf, Random, Statistics

problem(date; λ_risk=1e-7, λ=1.0) = load_problem(date; λ_bo=λ, λ_impact=λ, λ_risk, b=1.5)
with(p; alpha=p.alpha, w0=p.w0) = APS.Problem(p.tickers, p.kappa, p.b, p.gross, alpha, p.D, p.X, p.Sigma, p.spread,
    p.impact, w0, p.w_target, p.lb, p.ub)

function drifting_alpha(p, steps; rolling)
    rng, alpha, w0, ps = Xoshiro(0), copy(p.alpha), p.w0, APS.Problem[]
    for _ in 1:steps
        push!(ps, with(p; alpha=copy(alpha), w0))
        rolling && (w0 = vec(solve(ps[end]; threads=1)[1]))  # start from the previous portfolio
        alpha .+= 0.05 * std(p.alpha) .* randn(rng, length(alpha))
    end
    return ps
end

function main(args)
    out, reps, date = args[1], parse(Int, args[2]), get(args, 3, "20230831")
    p = problem(date)
    sequences = [
        "lambda_risk 1e-8 to 1e-4" => [problem(date; λ_risk) for λ_risk in 10 .^ range(-8, -4, 41)],
        "lambda_bo = lambda_impact 0.5 to 2" => [problem(date; λ) for λ in range(0.5, 2, 21)],
        "alpha drifts" => drifting_alpha(p, 21; rolling=false),
        "alpha drifts, rolling portfolio" => drifting_alpha(p, 21; rolling=true)]
    rows = NamedTuple[]
    for (name, ps) in sequences, rep in 1:reps, start in ("cold", "warm")
        dual = start == "warm" ? zeros(size(p.X, 2) + 2) : nothing
        for (step, q) in enumerate(ps)
            W, r = solve(q; threads=1, dual)
            push!(rows, (sequence=name, start, rep, step, solve_time=r.solve_time, r.iterations, termination_status=r.status,
                objective=objective_terms(q, W).objective, violation=violation(q, W)))
        end
    end
    df = DataFrame(rows)
    CSV.write(out, df)
    for g in groupby(df[df.step .> 1, :], [:sequence, :start])  # the first solve of a sequence is always cold
        t = 1e3 .* combine(groupby(g, :step), :solve_time => median => :t).t
        @printf("%-36s %s %.3f ms, %.1f iterations, not optimal %d\n", g.sequence[1], g.start[1], mean(t), mean(g.iterations),
            count(!=("OPTIMAL"), g.termination_status))
    end
    c = unstack(df[df.rep .== 1, :], [:sequence, :step], :start, :objective)
    @printf("largest objective difference between cold and warm: %.1e\n", maximum(abs, c.cold - c.warm))
end

main(ARGS)
