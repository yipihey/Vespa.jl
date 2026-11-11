# T0 time-table measurement: interpolation error of a_lm(D) (l<=20) of an LPT-moving shell.
# usage: julia --project=lib/ZoomLPT/test -t 16 reports/zoomlpt/scripts/timetable_bench.jl [n_elements]
using ZoomLPT, Printf, LinearAlgebra, Random
const Z = ZoomLPT
n = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 20000
lmax = 20; Dmin, Dmax = 0.01, 1.0
prob = Z.LPTShellProblem(; n, seed=1)
f(D) = Z.lpt_shell_alm(prob, D; lmax)[2:end]            # drop l=0 (constant, no force); index shift below
nl(l) = l^2 + l + 1 - 1:(l+1)^2 - 1                      # indices of degree l in the l>=1 vector
# dense validation grid (log-spaced and linear mix)
Dv = sort(unique(vcat(exp.(range(log(Dmin), log(Dmax); length=120)), range(Dmin, Dmax; length=120))))
Aex = hcat([f(D) for D in Dv]...)                        # (ncomp x nD) exact
scale_l = [maximum(norm(Aex[nl(l), k]) for k in eachindex(Dv)) for l in 1:lmax]
# acceleration probes
rng = MersenneTwister(5)
dirs = randn(rng, 3, 100); dirs ./= sqrt.(sum(abs2, dirs; dims=1))
rad = [0.8, 0.6]
function gfun(avec, r)             # avec excludes l=0 : prepend
    Z.eval_accel(vcat(0.0, avec), r .* dirs)
end
gex = [[gfun(Aex[:, k], r) for k in eachindex(Dv)] for r in rad]
gscale = [maximum(maximum(norm.(eachcol(g))) for g in gex[i]) for i in 1:2]
function measure(tbl)
    A = zeros(size(Aex)); G = [[zeros(3, 100) for _ in Dv] for _ in rad]
    out = zeros(size(Aex, 1))
    for (k, D) in enumerate(Dv)
        Z.eval!(out, tbl, D); A[:, k] = out
    end
    el = maximum(maximum(norm(A[nl(l), k] - Aex[nl(l), k]) for k in eachindex(Dv)) / scale_l[l] for l in 1:lmax)
    eg = Float64[]
    for (i, r) in enumerate(rad)
        e = maximum(maximum(norm.(eachcol(gfun(A[:, k], r) - gex[i][k]))) for k in eachindex(Dv))
        push!(eg, e / gscale[i])
    end
    return el, eg
end
println("n_elements=$n  lmax=$lmax  D in [$Dmin,$Dmax]; errors relative to max over D (alm: per-l block 2-norm; g: max |g| over D and 100 directions)")
println("| N | Cheb-D alm | Cheb-lnD alm | Cubic-D alm | Cubic-lnD alm | Cheb-D g(0.8) | Cheb-lnD g(0.8) | Cubic-D g(0.8) | Cubic-lnD g(0.8) | Cheb-D g(0.6) | Cheb-lnD g(0.6) | Cubic-D g(0.6) | Cubic-lnD g(0.6) |")
res = Dict{Tuple{Symbol,Int},Any}()
for N in (6, 8, 10, 12, 16, 20, 24, 32, 48, 64)
    row = Any[]; cols = []
    for (kind, var) in ((:cheb, :D), (:cheb, :lnD), (:cubic, :D), (:cubic, :lnD))
        nodes = Z.table_nodes(Dmin, Dmax, N; kind=kind === :cheb ? :cheb : :uniform, var)
        Y = hcat([f(D) for D in nodes]...)
        tbl = kind === :cheb ? Z.ChebTable(Y, Dmin, Dmax; var) : Z.CubicTable(Y, Dmin, Dmax; var)
        el, eg = measure(tbl); push!(cols, (el, eg))
    end
    @printf("| %d | %s | %s | %s |\n", N, join([@sprintf("%.1e", c[1]) for c in cols], " | "),
            join([@sprintf("%.1e", c[2][1]) for c in cols], " | "), join([@sprintf("%.1e", c[2][2]) for c in cols], " | "))
    flush(stdout)
end
