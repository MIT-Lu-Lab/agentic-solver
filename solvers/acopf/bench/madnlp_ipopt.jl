# MadNLP and Ipopt on cases of PGLib-OPF, in the polar formulation of ExaModelsPower. bench/run.sh starts it.
#
#   julia --project=bench bench/madnlp_ipopt.jl SOLVER OUT.csv CASE.m...
#
# SOLVER is madnlp or ipopt, followed by the solver for the linear systems: madnlp-ma27, ipopt-mumps, ...
using ExaModels, ExaModelsPower, MadNLP, NLPModelsIpopt, Printf, Statistics

const SOLVER, OUT = ARGS[1], ARGS[2]
const NAME, LINEAR = split(SOLVER, "-")
const TOLERANCE = get(ENV, "TOL", "1e-6")
const TOL = parse(Float64, TOLERANCE)
const LIMIT = parse(Float64, get(ENV, "LIMIT", "600"))
const RUNS = parse(Int, get(ENV, "RUNS", "3"))
if LINEAR == "ma27"
    @eval using HSL, HSL_jll
end

build(file) = redirect_stdout(() -> opf_model(file; form = Polar()), devnull)

"""(solved, status, iterations, objective, variables)"""
function solve(model)
    if NAME == "ipopt"
        hsl = LINEAR == "ma27" ? (; hsllib = HSL_jll.libhsl_path) : (;)
        # all residuals of the original problem that Ipopt lets us set, and no "acceptable" solutions
        r = ipopt(model; linear_solver = String(LINEAR), hsl..., tol = TOL, constr_viol_tol = TOL, acceptable_iter = 0,
                  max_iter = 100000, max_wall_time = LIMIT, print_level = 0, sb = "yes")
        status = string(r.solver_specific[:internal_msg])
        return status == "Solve_Succeeded", status, r.iter, r.objective, r.solution
    end
    linear = LINEAR == "ma27" ? (; linear_solver = MadNLP.Ma27Solver) : (;)
    # without acceptable_tol, MadNLP stops after 15 steps below 1e-6
    r = madnlp(model; linear..., tol = TOL, acceptable_tol = TOL, max_iter = 100000, max_wall_time = LIMIT,
               print_level = MadNLP.ERROR)
    return string(r.status) == "SOLVE_SUCCEEDED", string(r.status), r.iter, r.objective, Array(r.solution)
end

"""The rows of a table of a MATPOWER case."""
function table(text, name)
    block = match(Regex("mpc\\.$name\\s*=\\s*\\[(.*?)\\]", "s"), text)[1]
    lines = [strip(first(split(l, '%')), [' ', ';', '\t', '\r']) for l in split(block, '\n')]
    return [parse.(Float64, split(l)) for l in lines if !isempty(l)]
end

"""The solution in the format of build/acopf --sol, so that tools/verify.py can check it."""
function write_solution(path, file, objective, x, vars)
    text = read(file, String)
    buses = [Int(b[1]) for b in table(text, "bus") if b[2] != 4]
    active = Set(buses)
    gens = [k - 1 for (k, g) in enumerate(table(text, "gen")) if g[8] > 0 && Int(g[1]) in active]
    value(v) = x[v.offset+1:v.offset+v.length]
    va, vm, pg, qg = value(vars.va), value(vars.vm), value(vars.pg), value(vars.qg)
    @assert length(va) == length(buses) && length(pg) == length(gens)
    open(path, "w") do io
        println(io, "objective ", objective)
        foreach((i, a, v) -> println(io, "bus $i $a $v"), buses, va, vm)
        foreach((k, p, q) -> println(io, "gen $k $p $q"), gens, pg, qg)
    end
end

let model = build(ARGS[3])[1]   # compile everything before the first timed run
    solve(model)
end
for file in ARGS[3:end]
    name = replace(basename(file), "pglib_opf_case" => "", ".m" => "")
    model, vars = build(file)
    times = Float64[]
    local solved, status, iterations, objective, x
    for _ in 1:RUNS
        GC.gc()
        push!(times, @elapsed ((solved, status, iterations, objective, x) = solve(model)))
        solved || break
    end
    solved && write_solution(joinpath(splitext(OUT)[1], "$name.$SOLVER.$TOLERANCE.txt"), file, objective, x, vars)
    line = @sprintf("%s,%s,%s,%s,%s,%d,%.6f,%d", name, SOLVER, TOLERANCE, solved ? "solved" : "failed", status, iterations, median(times), length(times))
    open(io -> println(io, line), OUT, "a")
    println(line)
end
