# Writes a made-up instance in the format of the market data, so that the code runs without that data.
# Every number is drawn at random; no market data was used. Times and results differ from those in the README.
#   julia --project=@portfolio data/synthetic.jl [stocks, default 4000] [seed, default 1]
using DataFrames, LinearAlgebra, Parquet, Random

function main(n=4000, seed=1)
    rng = MersenneTwister(seed)
    factors = [:mktrf, :smb, :hml, :rmw, :cma, :umd]
    tickers = ["S" * lpad(i, 5, '0') for i in 1:n]
    save(kind, df) = write_parquet(joinpath(@__DIR__, "df_$(kind)_synthetic.parquet"), df)

    save("alpha", DataFrame(ticker=tickers, alpha=0.01 .* randn(rng, n)))

    # exposures: market beta around 1, the other factors around 0
    X = 0.5 .* randn(rng, n, 6)
    X[:, 1] .+= 1
    save("factor_exp", hcat(DataFrame(ticker=tickers), DataFrame(X, factors)))

    # annual factor covariance: volatilities of 8 to 20% and weak random correlations
    vol = [0.20, 0.10, 0.12, 0.08, 0.08, 0.14]
    A = I + 0.2 .* randn(rng, 6, 6)
    R = A * A'
    d = vol ./ sqrt.(diag(R))
    save("factor_cov", hcat(DataFrame(Matrix(Symmetric(d .* R .* d')), factors), DataFrame(__index_level_0__=String.(factors))))

    # large companies trade more, have a narrower spread and move less
    size = randn(rng, n)
    residual = @. 0.35 * exp(-0.25 * size + 0.2 * $randn(rng, n))
    save("stock_info", DataFrame(ticker=tickers,
        price=30 .* exp.(0.8 .* randn(rng, n)),                         # dollars
        adv=5e5 .* exp.(1.5 .* size .+ 0.5 .* randn(rng, n)),           # shares per day
        spread=1e-3 .* exp.(-0.7 .* size .+ 0.3 .* randn(rng, n)),      # fraction of the price
        rv=sqrt.(residual .^ 2 .+ 0.04), rv_residual=residual))         # annual volatility, total and without the factors
    println("wrote data/df_{alpha,factor_exp,factor_cov,stock_info}_synthetic.parquet with $n stocks")
end

main(parse.(Int, ARGS)...)
