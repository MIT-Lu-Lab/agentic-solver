# Which cone formulation and thread count suit MOSEK best on this machine?
#   julia bench/mosek_sweep.jl <csv> <threads, e.g. 1,4,8> <repetitions> [--T <periods>] dates...
include("mosek_rescaled.jl")

function sweep(args)
    out, threads, reps = args[1], parse.(Int, split(args[2], ',')), parse(Int, args[3])
    i = findfirst(==("--T"), args)
    T = i === nothing ? nothing : parse(Int, args[i+1])
    rows = NamedTuple[]
    for date in filter(d -> occursin(r"^(20\d{6}|synthetic)$", d), args), soc in (true, false)
        p = load_problem(date; λ_bo=1.0, λ_impact=1.0, λ_risk=1e-7, b=1.5, T)
        for th in threads, rep in 1:reps
            m = build(p, soc)
            set_silent(m)
            set_attribute(m, "MSK_IPAR_NUM_THREADS", th)
            optimize!(m)
            push!(rows, (instance=date, cones=soc ? "soc" : "power", threads=th, rep, solve_time=solve_time(m),
                iterations=barrier_iterations(m), termination_status=termination_status(m), objective=objective_value(m)))
            println(rows[end])
            CSV.write(out, DataFrame(rows))
        end
    end
end

sweep(ARGS)
