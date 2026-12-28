# The same problems as the JuMP scripts in a formulation that is kinder to MOSEK, as a stronger baseline:
# cost coefficients are moved into the cones so that all objective coefficients are O(1), the fixed final
# period is eliminated, and factor exposures are explicit variables shared by risk and bounds.
# With --soc, |d|^1.5 is modeled by two rotated second-order cones instead of a power cone.
#   julia bench/mosek_rescaled.jl <csv> <threads> [--soc] [--T <periods>] [--lambda_risk <x>] [dates...]
get!(ENV, "MOSEKLM_LICENSE_FILE", joinpath(homedir(), "mosek.lic"))  # must precede loading Mosek
include(joinpath(@__DIR__, "..", "julia", "APS.jl"))
using .APS, CSV, DataFrames, JuMP, LinearAlgebra, MosekTools, Parquet

function build(p, soc)
    n, T = size(p.spread)
    N = p.w_target === nothing ? T : T - 1
    m = Model(Mosek.Optimizer; add_bridges=false)
    @variable(m, w[1:n, 1:N])
    @variable(m, aw[1:n, 1:N])
    @variable(m, d[1:n, 1:T])
    @variable(m, z[1:n, 1:T])                # impact cost of each trade
    @variable(m, u[1:6, 1:N])
    @variable(m, risk[1:2, 1:N])
    L = sqrt(p.kappa) * Matrix(cholesky(Symmetric(p.Sigma)).L)
    D = sqrt.(p.kappa .* p.D)
    pos(t) = t == 0 ? p.w0 : t <= N ? w[:, t] : p.w_target
    half = AffExpr(0.5)
    for t in 1:T
        c = p.impact[:, t] .^ (1 / p.b)
        @constraint(m, d[:, t] .>= pos(t) .- pos(t - 1))
        @constraint(m, d[:, t] .>= pos(t - 1) .- pos(t))
        if soc  # with x = c d:  x^2 <= s z  and  s^2 <= x  give  z >= x^1.5
            s = @variable(m, [1:n])
            @constraint(m, [i = 1:n], [s[i], 0.5 * z[i, t], c[i] * d[i, t]] in RotatedSecondOrderCone())
            @constraint(m, [i = 1:n], [c[i] * d[i, t], half, s[i]] in RotatedSecondOrderCone())
        else
            @constraint(m, [i = 1:n], [z[i, t], 1.0, c[i] * d[i, t]] in MOI.PowerCone(1 / p.b))
        end
    end
    for t in 1:N
        @constraint(m, aw[:, t] .>= w[:, t])
        @constraint(m, aw[:, t] .>= -w[:, t])
        @constraint(m, sum(aw[:, t]) <= p.gross)
        @constraint(m, p.lb[1] <= sum(w[:, t]) <= p.ub[1])
        @constraint(m, u[:, t] .== p.X' * w[:, t])
        @constraint(m, [k = 1:6], p.lb[k+1] <= u[k, t] <= p.ub[k+1])
        @constraint(m, [risk[1, t]; half; L' * u[:, t]] in RotatedSecondOrderCone())
        @constraint(m, [risk[2, t]; half; D .* w[:, t]] in RotatedSecondOrderCone())
    end
    @objective(m, Max, sum(p.alpha' * w) - sum(p.spread .* d) - sum(z) - sum(risk))
    return m
end

function main(args)
    out, threads = args[1], parse(Int, args[2])
    rest = args[3:end]
    flag(name, default) = (i = findfirst(==(name), rest); i === nothing ? default : rest[i+1])
    T = "--T" in rest ? parse(Int, flag("--T", "")) : nothing
    dates = filter(d -> occursin(r"^(20\d{6}|synthetic)$", d), rest)
    λ = (λ_bo=1.0, λ_impact=1.0, λ_risk=parse(Float64, flag("--lambda_risk", "1e-7")))
    soldir = mkpath(joinpath(dirname(out), "mosek_solution"))
    rows = NamedTuple[]
    for date in (isempty(dates) ? DATES : dates)
        p = load_problem(date; λ..., b=1.5, T)
        m = build(p, "--soc" in rest)
        set_silent(m)
        set_attribute(m, "MSK_IPAR_NUM_THREADS", threads)
        optimize!(m)
        W = value.(m[:w])
        p.w_target === nothing || (W = hcat(W, p.w_target))
        push!(rows, (instance=date, termination_status=termination_status(m), solve_time=solve_time(m),
            barrier_iterations=barrier_iterations(m), objective=objective_value(m), λ...))
        write_parquet(joinpath(soldir, "$date.parquet"), hcat(DataFrame(ticker=p.tickers), DataFrame(W, Symbol.(1:size(W, 2)))))
        println(rows[end])
        CSV.write(out, DataFrame(rows))
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
