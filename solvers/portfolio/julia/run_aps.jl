# Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Same flags and output layout as bench/jump_model_{single,multi}_period.jl. Without --T: single-period model.
include("APS.jl")
using .APS, ArgParse, CSV, DataFrames, Parquet

function main()
    s = ArgParseSettings(description="Structured interior-point portfolio solver")
    @add_arg_table! s begin
        "--lambda_bo"; arg_type = Float64; default = 1.0
        "--lambda_impact"; arg_type = Float64; default = 1.0
        "--lambda_risk"; arg_type = Float64; default = 1e-7
        "--b"; arg_type = Float64; default = 1.5
        "--T"; arg_type = Int; help = "number of periods; omit for the single-period model"
        "--tol"; arg_type = Float64; default = 1e-8
        "--threads"; arg_type = Int; default = 0; help = "0: chosen from the problem size"
        "--csv_result_path"; required = true
        "--dates"; nargs = '*'; default = String[]
    end
    a = parse_args(s)
    λ = (λ_bo=a["lambda_bo"], λ_impact=a["lambda_impact"], λ_risk=a["lambda_risk"])
    T = a["T"]
    out = a["csv_result_path"]
    soldir = mkpath(joinpath(dirname(out), "aps_solution"))
    rows = NamedTuple[]
    for date in (isempty(a["dates"]) ? DATES : a["dates"])
        p = load_problem(date; λ..., b=a["b"], T)
        W, r = solve(p; threads=a["threads"], tol=a["tol"])
        t = objective_terms(p, W)
        push!(rows, (instance=date, termination_status=r.status, solve_time=r.solve_time, barrier_iterations=r.iterations,
            objective=r.objective, λ..., t.expected_return, t.bid_offer_cost, t.impact_cost, t.risk_cost,
            gap=r.bound - r.objective, violation=r.violation))
        sol = T === nothing ? DataFrame(ticker=p.tickers, w=W[:, 1]) :
              hcat(DataFrame(ticker=p.tickers), DataFrame(W, Symbol.(1:T)))
        write_parquet(joinpath(soldir, "$date.parquet"), sol)
        println("$date  $(r.status)  obj=$(r.objective)  gap=$(r.bound - r.objective)  it=$(r.iterations)  $(round(1e3 * r.solve_time, digits=2)) ms")
    end
    CSV.write(out, DataFrame(rows))
end

main()
