# P1c item 4: WIMP microhalo rehearsal with the nested solver. Needs p1b/wimp_L31_cut (p1b_wimp.jl).
#   julia --project=.. -t 8 p1c_wimp.jl [RUNDIR]
include(joinpath(@__DIR__, "deep_validate.jl")); include(joinpath(@__DIR__, "..", "..", "src", "deepdisp.jl")); using .DeepDisp; FFTW.set_num_threads(1)  # FFTW.jl spawn_apply segfaults intermittently with threaded plans (see memory: FFTW threading crash); LinearAlgebra.BLAS.set_num_threads(8)
dir = length(ARGS) >= 1 ? ARGS[1] : "/zpool/nvme/data/tabel_scratch/deepzoom/p1/p1b/wimp_L31_cut"
lg = parse_log(dir); lv = read_deep(joinpath(dir, "ic.hdf5"), lg.shift, 7); f = lv[end]; xs = Int64.(f.start) .+ f.n .÷ 2
t = @elapsed res = solve_deep(lv, BOX, xs); @printf("solve: %.1f s for %d levels (finest %s cells)\n", t, length(lv), f.n)
println("level  cell[pc/h]  rms(delta)  rms(psi')[Mpc/h]  rms(psi')/cell  rms(psi2')/cell  |V|[Mpc/h]")
for r in res[6:end]; h = BOX / 2.0^r.l; l = lv[r.l-6]
    @printf("  %2d  %.3e  %.4f  %.3e  %.3e  %.3e  %.5e\n", r.l, h * 1e6, std(l.δ), std(r.ψ), std(r.ψ) / h, std(r.ψ2) / h, norm(r.V)); end
# consistency at the finest level: trace of the least-squares linear gradient of psi' over the central half vs -mean(delta) (div psi = -delta)
r = res[end]; h = BOX / 2.0^r.l; n = r.n
c0 = n .÷ 4; w = ntuple(d -> c0[d]+1:3*n[d]÷4, 3); m = length.(w)
x = [collect(1.0:m[d]) .- (m[d] + 1) / 2 for d in 1:3]
X = hcat(ones(prod(m)), vec(x[1] .* ones(1, m[2], m[3])), vec(ones(m[1]) .* reshape(x[2], 1, :) .* ones(1, 1, m[3])), vec(ones(m[1], m[2]) .* reshape(x[3], 1, 1, :)))
tr = sum((X \ vec(r.ψ[w..., d]))[1+d] for d in 1:3) / h
@printf("finest: trace of linear gradient of psi' (central half) = %.4f ; -mean(delta) = %.4f  (tidal tensor T of the solver: mean trace %.4f)\n", tr, -mean(f.δ[w...]), mean(sum(r.T[w..., q] for q in 1:3)))
@printf("finest: |V| (uniform frame displacement of the patch) = %s Mpc/h = %.2e cells; max |psi'| = %.3e Mpc/h = %.1f cells; rms |psi2'| = %.2f cells\n", string(round.(r.V, sigdigits=5)), norm(r.V) / h, maximum(abs.(r.ψ)), maximum(abs.(r.ψ)) / h, std(r.ψ2) / h)
