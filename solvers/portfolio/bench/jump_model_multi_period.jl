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

function build_model(date, λ_bo, λ_impact, λ_risk, b, T)
    # === Load Data ===
    println("Loading data for date: $date")
    alpha_df = DataFrame(read_parquet("data/df_alpha_$(date).parquet"))
    factor_cov_df = DataFrame(read_parquet("data/df_factor_cov_$(date).parquet"))
    factor_exp_df = DataFrame(read_parquet("data/df_factor_exp_$(date).parquet"))
    stock_info_df = DataFrame(read_parquet("data/df_stock_info_$(date).parquet"))

    # === Data Preprocessing ===
    alpha_df = unique(dropmissing(alpha_df, :ticker), :ticker)
    factor_exp_df = unique(dropmissing(factor_exp_df, :ticker), :ticker)
    stock_info_df = unique(dropmissing(stock_info_df, :ticker), :ticker)

    stock_info_df = dropmissing(stock_info_df, [:rv, :rv_residual, :adv])
    stock_info_df = stock_info_df[stock_info_df.adv .!= 0, :]
    stock_info_df = stock_info_df[stock_info_df.spread .>= 0, :]

    tickers_alpha = Set(alpha_df[:, :ticker])
    tickers_exp = Set(factor_exp_df[:, :ticker])
    tickers_info = Set(stock_info_df[:, :ticker])
    common_tickers = intersect(intersect(tickers_alpha, tickers_exp), tickers_info)
    alpha_df = filter(row -> row[:ticker] in common_tickers, alpha_df)
    factor_exp_df = filter(row -> row[:ticker] in common_tickers, factor_exp_df)
    stock_info_df = filter(row -> row[:ticker] in common_tickers, stock_info_df)
    alpha_df = DataFrames.sort(alpha_df, :ticker)
    factor_exp_df = DataFrames.sort(factor_exp_df, :ticker)
    stock_info_df = DataFrames.sort(stock_info_df, :ticker)

    # Config

    # === Data preparation ===
    n = nrow(alpha_df)
    w0 = ones(n) ./ n
    alpha = alpha_df[:, :alpha]
    factor_names = [:mktrf, :smb, :hml, :rmw, :cma, :umd]
    row_labels = Symbol.(factor_cov_df[!, :__index_level_0__])
    matrix_values = Matrix{Float64}(factor_cov_df[:, factor_names])
    factor_cov = NamedArray(matrix_values, (row_labels, factor_names))
    factor_exp = Matrix(factor_exp_df[:, factor_names])
    D_diag = stock_info_df[:, :rv_residual] .^ 2
    factor_cov_L = cholesky(Symmetric(factor_cov)).L
    t_periods = 1:T
    u_shape_curve = @. 0.5 + 2 * (t_periods / T - 0.5)^2
    adv = (stock_info_df[:, :adv] / sum(u_shape_curve)) * u_shape_curve'
    spread = stock_info_df[:, :spread] / T

    price = stock_info_df[:, :price]
    gmv = 1e+6
    volatility_estimation = stock_info_df[:, :rv]

    # --- Target portfolio w_T ---
    w_T = zeros(n) ./ n 

    # === Optimization Model ===
    model = Model()

    # === Variables ===
    @variable(model, w[1:n, 1:T])
    @variable(model, abs_w[1:n, 1:T] >= 0)
    @variable(model, abs_delta_w[1:n, 1:T] >= 0)

    # === Objective ===
    expected_return = @expression(model, sum(alpha' * w[:, t] for t in 1:T))
    bid_offer_cost = @expression(model, sum(spread' * abs_delta_w[:, t] for t in 1:T))

    @variable(model, impact_per_portfolio[1:n, 1:T] >= 0)
    for t in 1:T
        for i in 1:n
            @constraint(model, [impact_per_portfolio[i, t], 1.0, abs_delta_w[i, t]] in MOI.PowerCone(1 / b))
        end
    end
    impact_cost = @expression(model, sum(volatility_estimation[i] / sqrt(252) * (gmv / adv[i, t] / price[i])^(b-1) * impact_per_portfolio[i, t] for i in 1:n, t in 1:T))

    @variable(model, risk_cost1[1:T] >= 0)
    @variable(model, risk_cost2[1:T] >= 0)
    
    temp = factor_exp * factor_cov_L # n*6
    for t in 1:T
        # Define the deviation from the target portfolio
        deviation_from_target = @expression(model, w[:, t] - w_T)

        # The rest of the logic is the same, but uses the deviation instead of w[:, t]
        sqrt_gmv_L_w = @expression(model, transpose(temp) * deviation_from_target * sqrt(gmv))
        @constraint(model, [risk_cost1[t]; 0.5; sqrt_gmv_L_w...] in MOI.RotatedSecondOrderCone(2 + 6))

        sqrt_gmv_L_w_diag = @expression(model, Diagonal(sqrt.(D_diag)) * deviation_from_target * sqrt(gmv))
        @constraint(model, [risk_cost2[t]; 0.5; sqrt_gmv_L_w_diag...] in MOI.RotatedSecondOrderCone(2 + n))
    end
    total_risk_cost = @expression(model, sum(risk_cost1[t] + risk_cost2[t] for t in 1:T))

    @objective(model, Max, expected_return - λ_bo * bid_offer_cost - λ_impact * impact_cost - λ_risk * total_risk_cost)

    # === Constraints ===
    # 2. Calculation of abs_delta_w (path-dependency constraint)
    @constraint(model, abs_delta_w[:, 1] .>= w[:, 1] - w0)
    @constraint(model, abs_delta_w[:, 1] .>= w0 - w[:, 1])
    for t in 2:T
        @constraint(model, abs_delta_w[:, t] .>= w[:, t] - w[:, t-1])
        @constraint(model, abs_delta_w[:, t] .>= w[:, t-1] - w[:, t])
    end

    for t in 1:T
        # 1. Calculation of abs_w
        @constraint(model, abs_w[:, t] .>= w[:, t])
        @constraint(model, abs_w[:, t] .>= -w[:, t])

        # 3. GMV / Budget constraint
        @constraint(model, sum(abs_w[:, t]) <= 1)

        # 4. Risk exposure Constraints
        @constraint(model, 0 <= sum(w[:, t]) <= 1)
        for factor in factor_names
            w0_exposure = dot(factor_exp_df[:, factor], w0)
            w_T_exposure = dot(factor_exp_df[:, factor], w_T)
            factor_lb = min(w0_exposure, w_T_exposure)
            factor_ub = max(w0_exposure, w_T_exposure)
            @constraint(model, factor_lb <= dot(factor_exp_df[:, factor], w[:, t]) <= factor_ub)
        end
    end
    @constraint(model, w[:, T] .== w_T)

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
    s.description = "Multi-period model with JuMP"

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
        "--T"
            help = "T"
            arg_type = Int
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
    T        = parsed_args["T"]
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
    println("T        = ", T)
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
        model, _, _ = build_model("20230831", λ_bo, λ_impact, λ_risk, b, T)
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
        model, tickers, objective_terms = build_model(date, λ_bo, λ_impact, λ_risk, b, T)

        if solver == "mosek"
            set_optimizer(model, Mosek.Optimizer)
            set_attribute(model, "MSK_IPAR_NUM_THREADS", threads)
            set_attribute(model, "MSK_IPAR_INTPNT_MAX_ITERATIONS", 5000)
            set_attribute(model, "MSK_DPAR_OPTIMIZER_MAX_TIME", 360.0)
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
            solution_df = DataFrame(ticker = tickers)
            for t in 1:T
                solution_df[!, Symbol(t)] = w_solution[:, t]
            end
            Parquet.write_parquet(joinpath(solution_dir, "$(date).parquet"), solution_df)
            println("Saved reshaped solution for $date.")
        end

    end

    CSV.write(csv_result_path, all_results)
    println("Done!")

end

main()
