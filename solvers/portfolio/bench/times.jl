# Repeated timings of this solver for several thread counts.
#   julia bench/times.jl <csv> <threads, e.g. 1,4,8; 0 = default> <repetitions> [--T <periods>] [--ipm] [--lambda_risk <x>] [dates...]
include(joinpath(@__DIR__, "..", "julia", "APS.jl"))
using .APS, CSV, DataFrames, Printf, Statistics

function main(args)
    out, threads, reps = args[1], parse.(Int, split(args[2], ',')), parse(Int, args[3])
    flag(name, default) = (i = findfirst(==(name), args); i === nothing ? default : args[i+1])
    T = "--T" in args ? parse(Int, flag("--T", "")) : nothing
    λ_risk = parse(Float64, flag("--lambda_risk", "1e-7"))
    dates = filter(d -> occursin(r"^(20\d{6}|synthetic)$", d), args)
    rows = NamedTuple[]
    for date in (isempty(dates) ? DATES : dates)
        p = load_problem(date; λ_bo=1.0, λ_impact=1.0, λ_risk, b=1.5, T)
        for th in threads, rep in 1:reps
            W, r = solve(p; threads=th, method="--ipm" in args ? :ipm : :auto)
            push!(rows, (instance=date, threads=th, rep, solve_time=r.solve_time, r.method, r.iterations, termination_status=r.status,
                objective=objective_terms(p, W).objective, gap=r.bound - r.objective, violation=violation(p, W)))
        end
    end
    df = DataFrame(rows)
    CSV.write(out, df)
    for g in groupby(df, :threads)  # per instance: median over repetitions
        t = 1e3 .* combine(groupby(g, :instance), :solve_time => median => :t).t
        @printf("threads %2d: mean of medians %8.3f ms, worst instance %8.3f, slowest run %8.3f, not optimal %d\n", g.threads[1],
            mean(t), maximum(t), 1e3 * maximum(g.solve_time), count(!=("OPTIMAL"), g.termination_status))
    end
end

main(ARGS)
