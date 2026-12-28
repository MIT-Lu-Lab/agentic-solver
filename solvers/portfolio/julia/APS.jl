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

# Data loading and C bindings for the structured solver (libaps).
module APS

using DataFrames, Parquet

export load_problem, solve, objective_terms, violation, DATES

const FACTORS = [:mktrf, :smb, :hml, :rmw, :cma, :umd]
const LIB = Ref(get(ENV, "APS_LIB", joinpath(@__DIR__, "..", "build", "libaps.so")))
const DATES = ["20220103", "20220201", "20220301", "20220401", "20220502", "20220601", "20220701", "20220801",
    "20220901", "20221003", "20221101", "20221201", "20230103", "20230201", "20230301", "20230403", "20230501",
    "20230601", "20230703", "20230801", "20230831"]

struct Problem
    tickers::Vector{String}
    kappa::Float64            # λ_risk * gmv
    b::Float64
    gross::Float64
    alpha::Vector{Float64}
    D::Vector{Float64}
    X::Matrix{Float64}
    Sigma::Matrix{Float64}
    spread::Matrix{Float64}   # scaled by λ_bo
    impact::Matrix{Float64}   # scaled by λ_impact
    w0::Vector{Float64}
    w_target::Union{Nothing,Vector{Float64}}
    lb::Vector{Float64}
    ub::Vector{Float64}
end

# Same filtering, alignment and coefficients as bench/jump_model_{single,multi}_period.jl.
# T === nothing: single-period model. Otherwise liquidate to zero over T periods.
function load_problem(date; λ_bo, λ_impact, λ_risk, b, T=nothing, gmv=1e6, data="data")
    read_df(k) = DataFrame(read_parquet(joinpath(data, "df_$(k)_$(date).parquet")))
    dedup(df) = unique(dropmissing(df, :ticker), :ticker)
    alpha_df, exp_df, info = dedup(read_df("alpha")), dedup(read_df("factor_exp")), dedup(read_df("stock_info"))
    cov_df = read_df("factor_cov")
    info = dropmissing(info, [:rv, :rv_residual, :adv])
    info = info[(info.adv .!= 0) .& (info.spread .>= 0), :]
    common = intersect(Set(alpha_df.ticker), Set(exp_df.ticker), Set(info.ticker))
    alpha_df, exp_df, info = (sort(filter(r -> r.ticker in common, d), :ticker) for d in (alpha_df, exp_df, info))

    n = nrow(alpha_df)
    X = Matrix{Float64}(exp_df[:, FACTORS])
    Sigma = Matrix{Float64}(cov_df[:, FACTORS])
    w0 = fill(1 / n, n)
    vol = Float64.(info.rv) ./ sqrt(252)
    if T === nothing
        adv = reshape(Float64.(info.adv), n, 1)
        spread = reshape(Float64.(info.spread), n, 1)
        w_target, lb, ub = nothing, [-0.001; fill(-0.1, 6)], [0.001; fill(0.1, 6)]
    else
        u = @. 0.5 + 2 * ((1:T) / T - 0.5)^2
        adv = (info.adv ./ sum(u)) * u'
        spread = repeat(info.spread ./ T, 1, T)
        w_target, e0 = zeros(n), X' * w0
        lb, ub = [0.0; min.(e0, 0.0)], [1.0; max.(e0, 0.0)]
    end
    impact = vol .* (gmv ./ adv ./ info.price) .^ (b - 1)
    return Problem(String.(alpha_df.ticker), λ_risk * gmv, b, 1.0, Float64.(alpha_df.alpha), info.rv_residual .^ 2, X,
        Sigma, λ_bo .* spread, λ_impact .* impact, w0, w_target, lb, ub)
end

struct CProblem
    n::Cint; T::Cint; nf::Cint
    kappa::Cdouble; b::Cdouble; gross::Cdouble
    alpha::Ptr{Cdouble}; D::Ptr{Cdouble}; X::Ptr{Cdouble}; Sigma::Ptr{Cdouble}
    spread::Ptr{Cdouble}; impact::Ptr{Cdouble}; w0::Ptr{Cdouble}; w_target::Ptr{Cdouble}
    lb::Ptr{Cdouble}; ub::Ptr{Cdouble}
end
struct COptions
    tol_feas::Cdouble; tol_gap::Cdouble
    max_iter::Cint; threads::Cint; verbose::Cint; method::Cint
end
struct CResult
    status::Cint; iterations::Cint
    pobj::Cdouble; dobj::Cdouble; viol::Cdouble; solve_time::Cdouble
    method::Cint
end

const STATUS = ("OPTIMAL", "ITERATION_LIMIT", "NUMERICAL_ERROR", "INVALID_MODEL")
const METHOD = (auto=0, ipm=1, dual_newton=2)

"""
Returns (W, info); `info.objective` is in the maximization form of the JuMP models.

`method=:ipm` forces the interior-point method. To speed up a sequence of similar single-period
problems, pass the same `dual=zeros(size(p.X, 2) + 2)` to every call: it carries the multipliers over.
"""
function solve(p::Problem; threads=0, tol=1e-8, max_iter=200, verbose=false, method=:auto, dual::Union{Nothing,Vector{Float64}}=nothing)
    n, T = size(p.spread)
    W = zeros(n, T)
    res = Ref(CResult(0, 0, 0, 0, 0, 0, 0))
    opt = Ref(COptions(tol, tol, max_iter, threads, verbose, METHOD[method]))
    dual === nothing || length(dual) == size(p.X, 2) + 2 || throw(DimensionMismatch("dual needs nf + 2 entries"))
    GC.@preserve p dual begin
        z = dual === nothing ? Ptr{Cdouble}(C_NULL) : pointer(dual)
        target = p.w_target === nothing ? Ptr{Cdouble}(C_NULL) : pointer(p.w_target)
        c = Ref(CProblem(n, T, size(p.X, 2), p.kappa, p.b, p.gross, pointer(p.alpha), pointer(p.D), pointer(p.X),
            pointer(p.Sigma), pointer(p.spread), pointer(p.impact), pointer(p.w0), target, pointer(p.lb), pointer(p.ub)))
        @ccall $(Libc.Libdl.dlsym(Libc.Libdl.dlopen(LIB[]), :aps_solve_warm))(c::Ref{CProblem}, opt::Ref{COptions}, z::Ptr{Cdouble}, W::Ptr{Cdouble}, res::Ref{CResult})::Cint
    end
    r = res[]
    return W, (status=STATUS[r.status+1], iterations=Int(r.iterations), objective=-r.pobj, bound=-r.dobj,
        violation=r.viol, solve_time=r.solve_time, method=keys(METHOD)[r.method+1])
end

"Objective terms of W recomputed from the data (λ_bo, λ_impact and λ_risk included)."
function objective_terms(p::Problem, W)
    Δ = abs.(W .- hcat(p.w0, W[:, 1:end-1]))
    U = p.X' * W
    ret = sum(p.alpha' * W)
    bo = sum(p.spread .* Δ)
    imp = sum(p.impact .* Δ .^ p.b)
    risk = p.kappa * (sum(U .* (p.Sigma * U)) + sum(p.D .* W .^ 2))
    return (objective=ret - bo - imp - risk, expected_return=ret, bid_offer_cost=bo, impact_cost=imp, risk_cost=risk)
end

"Largest absolute constraint violation of W."
function violation(p::Problem, W)
    E = vcat(sum(W, dims=1), p.X' * W)
    v = max(0.0, maximum(sum(abs, W, dims=1)) - p.gross, maximum(p.lb .- E), maximum(E .- p.ub))
    return p.w_target === nothing ? v : max(v, maximum(abs, W[:, end] - p.w_target))
end

end
