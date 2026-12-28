# Independent check of solutions written by `ucsolve -o`: runs UnitCommitment.jl's own validator,
# then recomputes the line flows from the package's shift factors and the total cost.
# Usage: julia --project=bench/julia bench/julia/validate.jl DIR NAME...   (reads DIR/<name with / replaced by _>.json)
using UnitCommitment, JSON, Printf
const UC = UnitCommitment
root = normpath(joinpath(@__DIR__, "..", ".."))

function objective(inst, sol)
    sc, T = inst.scenarios[1], inst.time
    cost = sum(sum(sol["Thermal production cost (\$)"][g.name]) + sum(sol["Startup cost (\$)"][g.name]) for g in sc.thermal_units)
    cost += sum(sum(sol["Load curtail (MW)"][b.name][t] * sc.power_balance_penalty[t] for t in 1:T) for b in sc.buses)
    # Net injections from production, load and curtailment, not from the file.
    inj = zeros(length(sc.buses), T)
    pos = Dict(b.name => i for (i, b) in enumerate(sc.buses))
    for b in sc.buses, t in 1:T
        inj[pos[b.name], t] += sol["Load curtail (MW)"][b.name][t] - b.load[t]
    end
    for g in sc.thermal_units, t in 1:T
        inj[pos[g.bus.name], t] += sol["Thermal production (MW)"][g.name][t]
    end
    imbalance = maximum(abs.(sum(inj, dims = 1)))
    over_total = 0.0
    if length(sc.lines) > 0 && any(minimum(l.normal_flow_limit) < 1e7 || minimum(l.emergency_flow_limit) < 1e7 for l in sc.lines)
        isf = UC._injection_shift_factors(buses = sc.buses, lines = sc.lines)
        lodf = UC._line_outage_factors(buses = sc.buses, lines = sc.lines, isf = isf)
        isf[abs.(isf).<0.005] .= 0
        lodf[abs.(lodf).<0.001] .= 0
        order = sortperm([b.offset for b in sc.buses])
        flow = isf * inj[order[2:end], :]
        for l in sc.lines, t in 1:T
            o = abs(flow[l.offset, t]) - l.normal_flow_limit[t]
            for c in sc.contingencies
                k = c.lines[1].offset
                o = max(o, abs(flow[l.offset, t] + lodf[l.offset, k] * flow[k, t]) - l.emergency_flow_limit[t])
            end
            if o > 1e-4
                over_total += o
                cost += o * l.flow_limit_penalty[t]
            end
        end
    end
    return cost, over_total, imbalance
end

for name in ARGS[2:end]
    file = joinpath(ARGS[1], replace(name, "/" => "_") * ".json")
    isfile(file) || (println(name, " no solution file"); continue)
    inst = UC.read(joinpath(root, "data", name * ".json.gz"))
    sol = JSON.parsefile(file)
    ok = UC.validate(inst, sol)
    cost, over, imb = objective(inst, sol)
    @printf("%-45s validator %-5s cost %.4f overflow %.4f MW imbalance %.1e MW\n", name, ok, cost, over, imb)
end
