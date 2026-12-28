# Gurobi baseline: UnitCommitment.jl default formulation + XavQiuWanThi2019 lazy security constraints.
# Instances that OUT.jsonl already contains are skipped.
# Usage: julia -t N --project=bench/julia bench/julia/baseline.jl OUT.jsonl THREADS TIMELIMIT NAME...
using UnitCommitment, Gurobi, JuMP, JSON, Logging, Printf
const UC = UnitCommitment
out, threads, tlim, names = ARGS[1], parse(Int, ARGS[2]), parse(Float64, ARGS[3]), ARGS[4:end]
done = isfile(out) ? Set(JSON.parse(l)["name"] for l in eachline(out) if !isempty(l)) : Set{String}()
const ENV_GRB = Gurobi.Env()
root = normpath(joinpath(@__DIR__, "..", ".."))
function run(name; tlim = tlim, save = true)
    t_read = @elapsed inst = UC.read(joinpath(root, "data", name * ".json.gz"))
    opt = optimizer_with_attributes(() -> Gurobi.Optimizer(ENV_GRB), "Threads" => threads, "MIPGap" => 1e-4, "OutputFlag" => 0)
    t_build = @elapsed model = UC.build_model(instance = inst, optimizer = opt)
    method = UC.XavQiuWanThi2019.Method(time_limit = tlim, gap_limit = 1e-4)
    # For case13659pegase, screening the lines takes more memory than the nodes have (2 L^2 numbers per
    # thread). None of its lines has a limit, so solving the model once is enough, and faster.
    lines = inst.scenarios[1].lines
    plain = length(lines) > 18000 && all(l -> minimum(l.normal_flow_limit) >= 1e8 && minimum(l.emergency_flow_limit) >= 1e8, lines)
    t_opt = @elapsed plain ? (JuMP.set_time_limit_sec(model, tlim); JuMP.optimize!(model)) : UC.optimize!(model, method)
    r = Dict("name" => name, "threads" => threads, "host" => gethostname(), "t_read" => t_read, "t_build" => t_build, "t_opt" => t_opt, "plain" => plain,
        "status" => string(termination_status(model)), "nvar" => num_variables(model))
    if has_values(model)
        r["obj"] = objective_value(model); r["bound"] = objective_bound(model); r["gap"] = relative_gap(model)
        r["nodes"] = MOI.get(model, MOI.NodeCount())
        if save
            f = joinpath(root, "results", "gurobi_solutions", replace(name, "/" => "_") * ".json"); mkpath(dirname(f))
            UC.write(f, UC.solution(model))
        end
    end
    return r
end
with_logger(NullLogger()) do
    for w in ("pglib-uc/rts_gmlc/2020-01-27", "matpower/case14/2017-02-01"); run(w; tlim = 20.0, save = false); end  # JIT warm-up
    for n in names
        n in done && continue
        r = try run(n) catch e; Dict("name" => n, "error" => sprint(showerror, e)) end
        open(io -> println(io, JSON.json(r)), out, "a")
        println(JSON.json(r)); flush(stdout); GC.gc()
    end
end
