# Compare a run of the JuMP scripts with a run of julia/run_aps.jl.
#   julia bench/compare.jl <mosek csv> <aps csv> [--T <periods>]
# Objective and violation of both solutions are recomputed here from the raw data.
include(joinpath(@__DIR__, "..", "julia", "APS.jl"))
using .APS, CSV, DataFrames, Parquet, Printf, Statistics

function main(args)
    i = findfirst(==("--T"), args)
    T = i === nothing ? nothing : parse(Int, args[i+1])
    mk, ap = CSV.read(args[1], DataFrame), CSV.read(args[2], DataFrame)
    sol(csv, name, date) = Matrix{Float64}(DataFrame(read_parquet(joinpath(dirname(csv), name * "_solution", "$date.parquet")))[:, 2:end])
    @printf("%-9s %10s %4s %10s %4s %9s %13s %11s %9s %9s\n", "date", "mosek[s]", "it", "aps[ms]", "it", "speedup",
        "obj (aps)", "aps-mosek", "viol mk", "viol aps")
    sp, df, vm, va = Float64[], Float64[], Float64[], Float64[]
    for r in eachrow(ap)
        date = string(r.instance)
        m = only(filter(x -> string(x.instance) == date, mk))
        p = load_problem(date; λ_bo=r.λ_bo, λ_impact=r.λ_impact, λ_risk=r.λ_risk, b=1.5, T)
        Wm, Wa = sol(args[1], "mosek", date), sol(args[2], "aps", date)
        om, oa = objective_terms(p, Wm).objective, objective_terms(p, Wa).objective
        push!(sp, m.solve_time / r.solve_time); push!(df, oa - om)
        push!(vm, violation(p, Wm)); push!(va, violation(p, Wa))
        @printf("%-9s %10.3f %4d %10.3f %4d %8.0fx %13.9f %11.2e %9.1e %9.1e\n", date, m.solve_time, m.barrier_iterations,
            1e3 * r.solve_time, r.barrier_iterations, sp[end], oa, df[end], vm[end], va[end])
    end
    @printf("speedup: min %.0fx  median %.0fx  geomean %.0fx   total time ratio %.0fx\n", minimum(sp), median(sp),
        exp(mean(log.(sp))), sum(mk.solve_time) / sum(ap.solve_time))
    @printf("objective aps - mosek (maximization): min %.2e  max %.2e;  worst violation: mosek %.1e  aps %.1e\n",
        minimum(df), maximum(df), maximum(vm), maximum(va))
end

main(ARGS)
