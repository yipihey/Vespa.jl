# R7: structure of the host block-local psi1 error vs the dense chain level: absolute numbers, face-distance bins, large/small scale split.  usage: julia -t 8 --project=../p10 test_err_struct.jl <meta> <ddchain> <l0> <lt> [nblocks=6] ; env OFFS (+-cells of block placement)
using Serialization, Printf, Statistics, Random, ZoomLPT, Panphasia, KernelAbstractions, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; Random.seed!(9); FFTW.set_num_threads(4)
dn, ddir, l0, lt = ARGS[1], ARGS[2], parse(Int, ARGS[3]), parse(Int, ARGS[4]); nbl = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 6; offs = parse(Int, get(ENV, "OFFS", "40"))
DS = parse(Float64, get(ENV, "DSCALE", "157.7502")); BL.HPSCALE[] = parse(Float64, get(ENV, "HPS", string(DS)))      # emulate the production convention: dense psi = DSCALE x psi(D=1); HPS = HP scale used
ch = BL.bl_context(dn; l_base=l0, order=1, hH=parse(Int, get(ENV, "HH", "32")), S=parse(Int, get(ENV, "SS", "48")))
d0 = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l0))); dd = deserialize(joinpath(ddir, @sprintf("L%02d.jls", lt)))
ab(A, V) = [DS .* Float64.(permutedims(A[:, :, :, k] .+ Float32(V[k]), (3, 2, 1))) for k in 1:3]
ch.base[l0] = (; lo=Tuple(Int.(ch.mt.lev[l0].p_abs)), psi=ab(d0.psi, d0.V), psi2=Vector{Array{Float64,3}}(), T=Vector{Array{Float64,3}}())
org = ch.mt.lev[lt].p_abs; n = dd.n; refall = ab(dd.psi, dd.V); rms(x) = sqrt(mean(abs2, x)); println("patch n=", n, " L", lt, " org=", org, "; base L", l0, " n=", d0.n, " org=", Tuple(ch.mt.lev[l0].p_abs))
res = Dict{Int,Vector{Float64}}(); tot = Float64[]; absr = Float64[]; psr = Float64[]; sm = Float64[]
for ib in 1:nbl
    lo = ntuple(a -> org[a] + div(n[a], 2) - 32 + rand(-offs:offs), 3); ix = ntuple(a -> lo[a] - org[a] + 1, 3)
    est = BL.fields_region(ch, lt, lo, lo .+ 63, [:psi])[:psi]; ref = [r[ix[3]:ix[3]+63, ix[2]:ix[2]+63, ix[1]:ix[1]+63] for r in refall]
    n_ = (64, 64, 64); plo = ntuple(a -> fld(lo[a], 2) - 3 - ch.S, 3); phi = ntuple(a -> fld(lo[a] + 63, 2) + 4 + ch.S, 3); plo, phi = BL.cubify(plo, phi)
    pf = BL.fields_region(ch, lt - 1, plo, phi, [:psi])[:psi]; lp = BL.lowpass(ch, pf, lt, lo, n_)
    hpr = [ref[c] .- lp[c] for c in 1:3]; hpe = [est[c] .- lp[c] for c in 1:3]; hpr = [x .- mean(x) for x in hpr]; hpe = [x .- mean(x) for x in hpe]
    cor = sum(sum(a .* b) for (a, b) in zip(hpr, hpe)) / sqrt(sum(sum(abs2, a) for a in hpr) * sum(sum(abs2, b) for b in hpe))
    @printf("block %d: HP part (psi - lowpass of parent): rms dense %.3e, rms block-local %.3e, rms difference %.3e, correlation %.4f\n", ib, sqrt(sum(rms(a)^2 for a in hpr)), sqrt(sum(rms(a)^2 for a in hpe)), sqrt(sum(rms(a .- b)^2 for (a, b) in zip(hpr, hpe))), cor)
    @printf("block %d: MEAN (rigid) error est-ref per comp [D=1 units x DSCALE]: %s\n", ib, join([@sprintf("%+.3e", mean(est[c] .- ref[c]) / DS) for c in 1:3], " "))
    E = [est[c] .- ref[c] for c in 1:3]; E = [e .- mean(e) for e in E]; R = [r .- mean(r) for r in ref]
    push!(tot, sqrt(sum(rms(e)^2 for e in E) / sum(rms(r)^2 for r in R))); push!(absr, sqrt(sum(rms(e)^2 for e in E))); push!(psr, sqrt(sum(rms(r)^2 for r in R)))
    fd = [min(i - 1, 64 - i, j - 1, 64 - j, k - 1, 64 - k) for i in 1:64, j in 1:64, k in 1:64]
    for (nm, lo_, hi_) in (("0-3", 0, 3), ("4-7", 4, 7), ("8-15", 8, 15), ("16-31", 16, 31)); m = (fd .>= lo_) .& (fd .<= hi_); push!(get!(res, lo_, Float64[]), sqrt(sum(sum(abs2, e[m]) / count(m) for e in E) / sum(rms(r)^2 for r in R))); end
    smth = [dropdims(mean(reshape(e, 8, 8, 8, 8, 8, 8); dims=(1, 3, 5)); dims=(1, 3, 5)) for e in E]     # 8^3-box means (large-scale part of the error)
    push!(sm, sqrt(sum(sum(abs2, s) / length(s) for s in smth) / sum(rms(r)^2 for r in R)))
end
@printf("rel error per block: %s (mean %.2e) | abs error rms mean %.2e, block psi rms (mean removed) mean %.2e\n", join([@sprintf("%.2e", x) for x in tot], " "), mean(tot), mean(absr), mean(psr))
@printf("error by distance to the block face (rel to block psi rms): %s\n", join([@sprintf("%d-: %.2e", k, mean(v)) for (k, v) in sort(collect(res))], "  "))
@printf("large-scale (8^3 box mean) part of the error: rel %.2e\n", mean(sm))
