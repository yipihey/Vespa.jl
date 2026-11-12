# sensitivity of the finest-level solution to pad / polynomial degree / source taper (L20 data).  julia --project=.. -t 8 p1c_sweep.jl RUNDIR
include(joinpath(@__DIR__, "deep_validate.jl")); include(joinpath(@__DIR__, "deepdisp.jl")); using .DeepDisp; FFTW.set_num_threads(1)  # FFTW.jl spawn_apply segfaults intermittently with threaded plans (see memory: FFTW threading crash); LinearAlgebra.BLAS.set_num_threads(8)
dir = ARGS[1]; lg = parse_log(dir); lv = read_deep(joinpath(dir, "ic.hdf5"), lg.shift, 7); f = lv[end]; xs = Int64.(f.start) .+ f.n .÷ 2
o = (f.n[1] - 64) ÷ 2; sl(x) = x[o+1:o+64, o+1:o+64, o+1:o+64]
base = solve_deep(lv, BOX, xs)[end]
rel(a, b) = std(sl(a) .- sl(b)) / std(sl(b)); relp(a, b) = std(detrend(sl(a), 10) .- detrend(sl(b), 10)) / std(detrend(sl(b), 10))
println("variant: rel rms diff to baseline (pad=n/2, bdeg=10, sring=min(n/8,12)) of psi1_x, psi2_x [raw / after deg-10 polynomial removal]")
for (tag, kw) in (("pad=n/4", (pad=24,)), ("pad=n", (pad=96,)), ("bdeg=6", (bdeg=6,)), ("bdeg=8", (bdeg=8,)), ("bdeg=12", (bdeg=12,)), ("sring_max=6", (sring_max=6,)))
    r = solve_deep(lv, BOX, xs; kw...)[end]
    @printf("  %-22s psi1: %.2e / %.2e   psi2: %.2e / %.2e\n", tag, rel(r.ψ[:, :, :, 1], base.ψ[:, :, :, 1]), relp(r.ψ[:, :, :, 1], base.ψ[:, :, :, 1]), rel(r.ψ2[:, :, :, 1], base.ψ2[:, :, :, 1]), relp(r.ψ2[:, :, :, 1], base.ψ2[:, :, :, 1]))
end
