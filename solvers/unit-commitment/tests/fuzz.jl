# Random small instances: ucsolve against UnitCommitment.jl with Gurobi, both to a gap of 1e-6.
# Usage: GUROBI_JL_USE_GUROBI_JLL=false julia --project=bench/julia tests/fuzz.jl UCSOLVE FOLDER FIRST_SEED LAST_SEED
# Writes the instances to FOLDER and keeps those with a difference.
using UnitCommitment, Gurobi, JuMP, JSON, Random, Logging, Printf
const UC = UnitCommitment
prog, dir, first_seed, last_seed = ARGS[1], ARGS[2], parse(Int, ARGS[3]), parse(Int, ARGS[4])
mkpath(dir)
const GRB = Gurobi.Env(Dict{String,Any}("OutputFlag" => 0))

connected(B, lines, out) = begin
    seen, todo = Set([1]), [1]
    while !isempty(todo)
        b = pop!(todo)
        for (k, (i, j)) in enumerate(lines)
            k == out && continue
            for (x, y) in ((i, j), (j, i)); if x == b && !(y in seen); push!(seen, y); push!(todo, y); end; end
        end
    end
    length(seen) == B
end

function instance(rng)
    u(a, b) = round(a + (b - a) * rand(rng), digits = 2)
    T, N, B = rand(rng, 3:14), rand(rng, 2:8), rand(rng) < 0.3 ? 1 : rand(rng, 2:6)
    gens = Dict{String,Any}()
    total = 0.0
    for g in 1:N
        pmin = u(5, 60); K = rand(rng, 0:4)
        mw = [pmin]; cost = [u(50, 1500)]; slope = u(5, 30)
        for _ in 1:K; push!(mw, round(mw[end] + u(5, 60), digits = 2)); push!(cost, round(cost[end] + slope * (mw[end] - mw[end-1]), digits = 4)); slope += u(0, 15); end
        pmax = mw[end]; total += pmax
        S = rand(rng, 1:3); delays = [1]; su = [u(0, 800)]
        for _ in 2:S; push!(delays, delays[end] + rand(rng, 1:4)); push!(su, su[end] + u(0, 600)); end
        on = rand(rng) < 0.6
        d = Dict{String,Any}("Bus" => "b$(rand(rng, 1:B))", "Type" => "Thermal", "Production cost curve (MW)" => mw, "Production cost curve (\$)" => cost,
            "Startup delays (h)" => delays, "Startup costs (\$)" => su, "Minimum uptime (h)" => rand(rng, 1:6), "Minimum downtime (h)" => rand(rng, 1:6),
            "Initial status (h)" => on ? rand(rng, 1:8) : -rand(rng, 1:8), "Initial power (MW)" => on ? u(pmin, pmax) : 0.0)
        rand(rng) < 0.6 && (d["Ramp up limit (MW)"] = u(8, 80))
        rand(rng) < 0.6 && (d["Ramp down limit (MW)"] = u(8, 80))
        rand(rng) < 0.5 && (d["Startup limit (MW)"] = u(pmin, pmax + 10))
        rand(rng) < 0.5 && (d["Shutdown limit (MW)"] = u(pmin, pmax + 10))
        rand(rng) < 0.05 && (d["Must run?"] = true)
        (g == 1 || rand(rng) < 0.7) && (d["Reserve eligibility"] = ["r1"])  # UnitCommitment.jl needs at least one unit
        gens["g$g"] = d
    end
    share = rand(rng, B) .+ 0.05; share ./= sum(share); level = u(0.4, 0.95) * total
    shape = [0.55 + 0.45 * rand(rng) for _ in 1:T]
    inst = Dict{String,Any}("Parameters" => Dict("Version" => "0.3", "Time horizon (h)" => T, "Power balance penalty (\$/MW)" => 1000.0), "Generators" => gens,
        "Buses" => Dict("b$b" => Dict("Load (MW)" => [round(level * shape[t] * share[b], digits = 2) for t in 1:T]) for b in 1:B),
        "Reserves" => Dict("r1" => Dict("Type" => "Spinning", "Amount (MW)" => [round(u(0, 0.12) * level * shape[t], digits = 2) for t in 1:T])))
    if B > 1
        ends = [(rand(rng, 1:b-1), b) for b in 2:B]
        for _ in 1:rand(rng, 0:B); i, j = rand(rng, 1:B), rand(rng, 1:B); i != j && push!(ends, (i, j)); end
        lines = Dict{String,Any}()
        for (k, (i, j)) in enumerate(ends)
            l = Dict{String,Any}("Source bus" => "b$i", "Target bus" => "b$j", "Susceptance (S)" => u(5, 60), "Flow limit penalty (\$/MW)" => 5000.0)
            if rand(rng) < 0.7; f = u(0.05, 0.5) * level; l["Normal flow limit (MW)"] = round(f, digits = 2); l["Emergency flow limit (MW)"] = round(f * u(1, 1.3), digits = 2); end
            lines["l$k"] = l
        end
        inst["Transmission lines"] = lines
        inst["Contingencies"] = Dict("c$k" => Dict("Affected lines" => ["l$k"]) for k in 1:length(ends) if connected(B, ends, k) && rand(rng) < 0.7)
    end
    return inst
end

function main()
    bad = infeasible = overloaded = curtailed = 0
    for seed in first_seed:last_seed
        file = joinpath(dir, "fuzz_$seed.json")
        open(io -> JSON.print(io, instance(MersenneTwister(seed)), 1), file, "w")
        inst = UC.read(file)
        model = UC.build_model(instance = inst, optimizer = optimizer_with_attributes(() -> Gurobi.Optimizer(GRB), "Threads" => 4, "MIPGap" => 1e-6, "FeasibilityTol" => 1e-9, "IntFeasTol" => 1e-9))
        try
            with_logger(NullLogger()) do; UC.optimize!(model, UC.XavQiuWanThi2019.Method(time_limit = 60.0, gap_limit = 1e-6)); end
        catch
            # UnitCommitment.jl looks for overloaded lines even if there is no solution.
            termination_status(model) in (MOI.INFEASIBLE, MOI.INFEASIBLE_OR_UNBOUNDED) || rethrow()
        end
        out = read(ignorestatus(`$prog -t 4 -q -g 1e-6 -l 60 --no-pin -o $file.sol $file`), String)
        ours = match(r"obj (\S+) bound (\S+) gap (\S+) nodes \S+ violation (\S+)", out)
        verdict = "ok"
        if !has_values(model)
            infeasible += 1
            startswith(out, "INFEASIBLE") || (verdict = "Gurobi: $(termination_status(model)), ucsolve: $(strip(out))")
        elseif ours === nothing || !isfile(file * ".sol")  # wrongly infeasible, or no solution within the time limit
            verdict = "Gurobi: $(objective_value(model)), ucsolve: $(strip(out))"
        else
            obj, bound, gap, viol = parse.(Float64, ours.captures)
            ref, low = objective_value(model), objective_bound(model)
            tol = 1e-6 * abs(ref) + 1e-3
            sol = JSON.parsefile(file * ".sol")
            overloaded += any(any(>(1e-6), v) for v in values(get(sol, "Line overflow (MW)", Dict())))
            curtailed += any(any(>(1e-6), v) for v in values(sol["Load curtail (MW)"]))
            if bound > ref + tol || low > obj + tol || abs(obj - ref) > 2tol || viol > 1e-6 || gap > 1.01e-6 || !UC.validate(inst, sol)
                verdict = @sprintf("Gurobi [%.6f, %.6f], ucsolve [%.6f, %.6f], violation %.1e", low, ref, bound, obj, viol)
            end
        end
        if verdict == "ok"; rm(file); rm(file * ".sol", force = true); else; bad += 1; println("seed $seed: $verdict"); end
        flush(stdout)
    end
    println("$(last_seed - first_seed + 1) instances, $infeasible infeasible, $curtailed with curtailment, $overloaded with overloaded lines, $bad with a difference")
    exit(bad > 0)
end
main()
