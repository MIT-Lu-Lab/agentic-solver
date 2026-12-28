using JuMP, LinearAlgebra, Statistics
using DataFrames, Parquet
using MathOptInterface
using NamedArrays
get!(ENV, "MOSEKLM_LICENSE_FILE", joinpath(homedir(), "mosek.lic"))  # must precede loading Mosek
using MosekTools, Mosek
using Ipopt, Clarabel, SCS
const MOI = MathOptInterface
using ArgParse, CSV
using LinearAlgebra, SparseArrays, Random, JuMP
using Printf

const DATES = ["20220103", "20220201", "20220301", "20220401", "20220502", "20220601", "20220701", "20220801",
    "20220901", "20221003", "20221101", "20221201", "20230103", "20230201", "20230301", "20230403",
    "20230501", "20230601", "20230703", "20230801", "20230831"]

function build_model(date, λ_bo, λ_impact, λ_risk, b)
    # === Load Data ===
    alpha_df = DataFrame(read_parquet("data/df_alpha_$(date).parquet"))
    factor_cov_df = DataFrame(read_parquet("data/df_factor_cov_$(date).parquet"))
    factor_exp_df = DataFrame(read_parquet("data/df_factor_exp_$(date).parquet"))
    stock_info_df = DataFrame(read_parquet("data/df_stock_info_$(date).parquet"))

    # === Data Preprocessing ===
    # Remove duplicates and missing values
    alpha_df = unique(dropmissing(alpha_df, :ticker), :ticker)
    factor_exp_df = unique(dropmissing(factor_exp_df, :ticker), :ticker)
    stock_info_df = unique(dropmissing(stock_info_df, :ticker), :ticker)

    stock_info_df = dropmissing(stock_info_df, [:rv, :rv_residual, :adv])
    stock_info_df = stock_info_df[stock_info_df.adv .!= 0, :]
    stock_info_df = stock_info_df[stock_info_df.spread .>= 0, :]

    # Common tickers
    tickers_alpha = Set(alpha_df[:, :ticker])
    tickers_exp = Set(factor_exp_df[:, :ticker])
    tickers_info = Set(stock_info_df[:, :ticker])
    common_tickers = intersect(intersect(tickers_alpha, tickers_exp), tickers_info)

    # Sort dataframes by ticker
    alpha_df = filter(row -> row[:ticker] in common_tickers, alpha_df)
    factor_exp_df = filter(row -> row[:ticker] in common_tickers, factor_exp_df)
    stock_info_df = filter(row -> row[:ticker] in common_tickers, stock_info_df)

    alpha_df = DataFrames.sort(alpha_df, :ticker)
    factor_exp_df = DataFrames.sort(factor_exp_df, :ticker)
    stock_info_df = DataFrames.sort(stock_info_df, :ticker)

    # === Data preparation ===
    n = nrow(alpha_df)             # number of securities
    w0 = ones(n) ./ n              # initial weights, uniform for now
    alpha = alpha_df[:, :alpha]    # expected returns

    # Factor covariance matrix (Σ_f)
    factor_names = [:mktrf, :smb, :hml, :rmw, :cma, :umd]
    row_labels = Symbol.(factor_cov_df[!, :__index_level_0__])
    matrix_values = Matrix{Float64}(factor_cov_df[:, factor_names])
    factor_cov = NamedArray(matrix_values, (row_labels, factor_names))

    # Factor exposures
    factor_exp = Matrix(factor_exp_df[:, factor_names])

    # Risk model: Σ = X Σ_f Xᵀ + D
    D_diag = stock_info_df[:, :rv_residual] .^ 2
    factor_cov_L = cholesky(Symmetric(factor_cov)).L # 6*6

    # Bid-offer spread (used in bid_offer term)
    spread = stock_info_df[:, :spread]

    # ADV and price used in impact model
    adv = stock_info_df[:, :adv]        # average daily volume 
    price = stock_info_df[:, :price]    # price

    gmv = 1e+6
    volatility_estimation = stock_info_df[:, :rv] # Realized volatility

    # === Optimization Model ===
    model = Model()

    @variable(model, w[1:n])
    @variable(model, abs_w[1:n] >= 0)
    @variable(model, abs_delta_w[1:n] >= 0)

    # === Objective ===
    expected_return = @expression(model, alpha' * w)
    bid_offer_cost = @expression(model, spread' * abs_delta_w)
    @variable(model, impact_per_portfolio[1:n] >= 0)
    for i in 1:n
        @constraint(model, [impact_per_portfolio[i], 1.0, abs_delta_w[i]] in MOI.PowerCone(1 / b))
    end
    @expression(model, impact_cost, sum(volatility_estimation[i] / sqrt(252) * (gmv / adv[i] / price[i])^(b-1) * impact_per_portfolio[i] for i in 1:n))

    # Use Rotated Second Order Cone for quadratic risk model: w' * risk_matrix * w * gmv
    @variable(model, risk_cost1 >= 0)
    @variable(model, risk_cost2 >= 0)
    
    # Decompose the risk matrix: Σ = X Σ_f X' + D
    # For RSOC, we need to represent ||sqrt(gmv) * sqrt(Σ) * w||^2 <= risk_cost * 0.5
    
    # Method 1: Use Cholesky decomposition of the full risk matrix
    temp = factor_exp * factor_cov_L # n*6
    sqrt_gmv_L_w = @expression(model, transpose(temp) * w * sqrt(gmv))
    
    # Rotated Second Order Cone: ||sqrt_gmv_L_w||^2 <= risk_cost * 0.5
    # RSOC dimension = 2 + n (risk_cost, 0.5, and n components of sqrt_gmv_L_w)
    @constraint(model, [risk_cost1; 0.5; sqrt_gmv_L_w...] in MOI.RotatedSecondOrderCone(2 + 6))

    sqrt_gmv_L_w_diag = @expression(model, Diagonal(sqrt.(D_diag)) * w * sqrt(gmv))
    @constraint(model, [risk_cost2; 0.5; sqrt_gmv_L_w_diag...] in MOI.RotatedSecondOrderCone(2 + n))
    total_risk_cost = @expression(model, risk_cost1 + risk_cost2)

    @objective(model, Max, expected_return - λ_bo * bid_offer_cost - λ_impact * impact_cost - λ_risk * total_risk_cost)

    # === Constraints ===

    # 1. Calculation of abs w
    @constraint(model, abs_w >= w)
    @constraint(model, abs_w >= -w)

    # 2. Calculation of abs_delta_w
    @constraint(model, abs_delta_w >= w - w0)
    @constraint(model, abs_delta_w >= w0 - w)

    # 3. GMV / Budget constraint
    @constraint(model, sum(abs_w) <= 1)

    # 4. Risk exposure Constraints
    # 4.1. Market exposure(usually very tight, even = 0)
    @constraint(model, -0.001 <= sum(w) <= 0.001)

    # 4.2. Beta exposure
    @constraint(model, -0.1 <= dot(factor_exp_df[:, :mktrf], w) <= 0.1)

    # 4.3 Fama-French 5 factor exposure
    @constraint(model, -0.1 <= dot(factor_exp_df[:, :smb], w) <= 0.1)
    @constraint(model, -0.1 <= dot(factor_exp_df[:, :hml], w) <= 0.1)
    @constraint(model, -0.1 <= dot(factor_exp_df[:, :rmw], w) <= 0.1)
    @constraint(model, -0.1 <= dot(factor_exp_df[:, :cma], w) <= 0.1)
    @constraint(model, -0.1 <= dot(factor_exp_df[:, :umd], w) <= 0.1)

    objective_terms = Dict(
        "expected_return" => expected_return,
        "bid_offer_cost" => bid_offer_cost,
        "impact_cost" => impact_cost,
        "total_risk_cost" => total_risk_cost
    )

    return model, alpha_df.ticker, objective_terms
end


function parse_commandline()
    s = ArgParseSettings()
    s.description = "Single-period model with JuMP"

    @add_arg_table! s begin
        "--lambda_bo"
            help = "λ_bo"
            arg_type = Float64
            required = true
        "--lambda_impact"
            help = "λ_impact"
            arg_type = Float64
            required = true
        "--lambda_risk"
            help = "λ_risk"
            arg_type = Float64
            required = true
        "--b"
            help = "b"
            arg_type = Float64
            required = true
        "--csv_result_path"
            help = "csv result path"
            arg_type = String
            required = true
        "--solver"
            help = "solver"
            arg_type = String
            required = true
        "--threads"
            help = "threads"
            arg_type = Int
            required = true
        "--dates"
            help = "names of the instances in data/; default: the 21 dates of the benchmark"
            nargs = '*'
            default = String[]
    end

    return parse_args(s)
end


function main()
    parsed_args = parse_commandline()

    # === Optimization Parameters from Shell ===
    λ_bo     = parsed_args["lambda_bo"]
    λ_impact = parsed_args["lambda_impact"]
    λ_risk   = parsed_args["lambda_risk"]
    b        = parsed_args["b"]
    solver = parsed_args["solver"]
    csv_result_path = parsed_args["csv_result_path"]
    threads = parsed_args["threads"]
    solution_dir = joinpath(dirname(csv_result_path), solver * "_solution")
    if !isdir(solution_dir)
        mkdir(solution_dir; mode=0o777)
    end

    println("="^30)
    println("Parameters:")
    println("λ_bo     = ", λ_bo)
    println("λ_impact = ", λ_impact)
    println("λ_risk   = ", λ_risk)
    println("b        = ", b)
    println("solver   = ", solver)
    println("threads  = ", threads)
    println("csv_result_path = ", csv_result_path)
    println("="^30)
    
    all_results = DataFrame(
        instance = String[],
        termination_status = Any[],
        solve_time = Float64[],
        barrier_iterations = Int[],
        objective = Float64[],
        λ_bo = Float64[],
        λ_impact = Float64[],
        λ_risk = Float64[],
        expected_return = Float64[],
        bid_offer_cost = Float64[],
        impact_cost = Float64[],
        total_risk_cost = Float64[],
    )

    # --- Time Horizon ---
    if solver == "cuclarabel"
        # solve once before timing, so that compilation is not counted
        model, _, _ = build_model("20230831", λ_bo, λ_impact, λ_risk, b)
        set_optimizer(model, Clarabel.Optimizer)
        set_optimizer_attribute(model, "max_iter", 5000)
        set_optimizer_attribute(model, "time_limit", 360)
        set_optimizer_attribute(model, "reduced_tol_gap_abs", 1e-8)
        set_optimizer_attribute(model, "reduced_tol_gap_rel", 1e-8)
        set_optimizer_attribute(model, "reduced_tol_feas", 1e-8)
        set_optimizer_attribute(model, "reduced_tol_ktratio", 1e-6)
        set_optimizer_attribute(model, "direct_solve_method", :cudss)
        set_silent(model)
        optimize!(model)
    end

    for date in (isempty(parsed_args["dates"]) ? DATES : parsed_args["dates"])
        model, tickers, objective_terms = build_model(date, λ_bo, λ_impact, λ_risk, b)

        if solver == "mosek"
            set_optimizer(model, Mosek.Optimizer)
            set_attribute(model, "MSK_IPAR_NUM_THREADS", threads)
            set_attribute(model, "MSK_IPAR_INTPNT_MAX_ITERATIONS", 5000)
            set_attribute(model, "MSK_DPAR_OPTIMIZER_MAX_TIME", 900.0)
        elseif solver == "ipopt"
            set_optimizer(model, Ipopt.Optimizer)
        elseif solver == "clarabel"
            set_optimizer(model, Clarabel.Optimizer)
            set_optimizer_attribute(model, "max_threads", threads)
            set_optimizer_attribute(model, "max_iter", 5000)
            set_optimizer_attribute(model, "time_limit", 360)
            set_optimizer_attribute(model, "reduced_tol_gap_abs", 1e-8)
            set_optimizer_attribute(model, "reduced_tol_gap_rel", 1e-8)
            set_optimizer_attribute(model, "reduced_tol_feas", 1e-8)
            set_optimizer_attribute(model, "reduced_tol_ktratio", 1e-6)
        elseif solver == "cuclarabel"
            set_optimizer(model, Clarabel.Optimizer)
            set_optimizer_attribute(model, "max_iter", 5000)
            set_optimizer_attribute(model, "time_limit", 360)
            set_optimizer_attribute(model, "reduced_tol_gap_abs", 1e-8)
            set_optimizer_attribute(model, "reduced_tol_gap_rel", 1e-8)
            set_optimizer_attribute(model, "reduced_tol_feas", 1e-8)
            set_optimizer_attribute(model, "reduced_tol_ktratio", 1e-6)
            set_optimizer_attribute(model, "direct_solve_method", :cudss)
        elseif solver == "scs1e-4"
            set_optimizer(model, SCS.Optimizer)
            set_attribute(model, "time_limit_secs", 360)
            set_attribute(model, "eps_abs", 1e-4)
            set_attribute(model, "eps_rel", 1e-4)
        elseif solver == "scs1e-6"
            set_optimizer(model, SCS.Optimizer)
            set_attribute(model, "time_limit_secs", 360)
            set_attribute(model, "eps_abs", 1e-6)
            set_attribute(model, "eps_rel", 1e-6)
        else
            error("Unknown solver: $solver")
        end

        # Solve
        optimize!(model)
        if occursin("scs", solver)
            # SCS does not report barrier_iterations
            push!(all_results, (
                date, termination_status(model), solve_time(model), missing, objective_value(model),
                parsed_args["lambda_bo"], parsed_args["lambda_impact"], parsed_args["lambda_risk"],
                value(objective_terms["expected_return"]),
                value(objective_terms["bid_offer_cost"]),
                value(objective_terms["impact_cost"]),
                value(objective_terms["total_risk_cost"]),
            );promote=true)
        elseif solver == "cuclarabel"
            push!(all_results, (
                date, termination_status(model), solve_time(model), barrier_iterations(model), objective_value(model),
                parsed_args["lambda_bo"], parsed_args["lambda_impact"], parsed_args["lambda_risk"],
                missing,
                missing,
                missing,
                missing,
            );promote=true)
        else
            # the other solvers do
            push!(all_results, (
                date, termination_status(model), solve_time(model), barrier_iterations(model), objective_value(model),
                parsed_args["lambda_bo"], parsed_args["lambda_impact"], parsed_args["lambda_risk"],
                value(objective_terms["expected_return"]),
                value(objective_terms["bid_offer_cost"]),
                value(objective_terms["impact_cost"]),
                value(objective_terms["total_risk_cost"]),
            );promote=true)
        end
        
        if solver != "cuclarabel"
            w_solution = value.(model[:w])
            solution_df = DataFrame(ticker = tickers, w = w_solution)
            Parquet.write_parquet(joinpath(solution_dir, "$(date).parquet"), solution_df)
            println("Saved reshaped solution for $date.")
        end

    end

    CSV.write(csv_result_path, all_results)
    println("Done!")

end

main()
