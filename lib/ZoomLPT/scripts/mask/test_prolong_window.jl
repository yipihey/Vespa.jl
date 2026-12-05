# the block-wise prolongation (prolong_chain_window) against prolong_ka applied level by level on full levels (KA CPU backend, Float64)
using ZoomLPT, KernelAbstractions, Random, Printf
const DD = ZoomLPT.DeepDisp; Random.seed!(3); m = 8
w = DD.KAWork(KernelAbstractions.CPU(), Float64)
lcut = 10; L = 13; nc = 44; lv = Dict{Int,Any}(lcut => DD.DLevel(lcut, (1000, 2000, 3000), (nc, nc + 4, nc - 2), zeros(0, 0, 0)))
for l in lcut+1:L; p = lv[l-1]; lv[l] = DD.DLevel(l, ntuple(d -> 2 * p.start[d] + 6, 3), ntuple(d -> 2 * p.n[d] - 12, 3), zeros(0, 0, 0)); end
A0 = rand(Float64, lv[lcut].n..., 3)
full = Any[A0]; for l in lcut+1:L; push!(full, DD.prolong_ka(w, full[end], lv[l-1], lv[l]; m)); end
bands = Dict(l => map(W -> DD._bandm(W, m), DD.interp_mats(lv[l], lv[l-1], m)) for l in lcut+1:L)
for rng in ((5:30, 10:40, 3:25), (1:lv[L].n[1], 1:12, 20:30), (lv[L].n[1]:lv[L].n[1], 7:7, 1:1), (lv[L].n[1]-9:lv[L].n[1], lv[L].n[2]-9:lv[L].n[2], lv[L].n[3]-9:lv[L].n[3]))
    Wn = DD.prolong_chain_window(w, A0, bands, lcut, L, rng; m); ref = full[end][rng..., :]
    @printf("window %s: max |window - full chain| = %.3e (rms of the field %.3e)\n", string(length.(rng)), maximum(abs.(Wn .- ref)), sqrt(sum(abs2, ref) / length(ref)))
end

# ---- the provider: block-wise path (ld.sel given at every level) against the full-level path (sel = nothing, then selected)
lcut = 10; lv = Dict{Int,Any}(lcut => DD.DLevel(lcut, (0, 0, 0), (nc, nc + 4, nc - 2), zeros(0, 0, 0)))      # provider frame: the first level starts at 0
for l in lcut+1:L; p = lv[l-1]; lv[l] = DD.DLevel(l, ntuple(d -> 2 * p.start[d] + 6, 3), ntuple(d -> 2 * p.n[d] - 12, 3), zeros(0, 0, 0)); end
levs = lcut:L; fld0 = rand(MersenneTwister(1), lv[lcut].n..., 3); Vl = [0.01, 0.02, 0.03]
inner(ld) = (copy(fld0), nothing, copy(Vl), zeros(3))
lays = [(l, lv[l].start, lv[l].n) for l in levs]
mk(l, sel; first=false) = (; level=l, start=lv[l].start, shift=(0, 0, 0), n=lv[l].n, q_ref=Float64[(lv[lcut].start[d] + lv[lcut].n[d] / 2 + 0.5) / 2.0^lcut for d in 1:3], dx=1.0 / 2.0^l, first=first, sel=sel)
pold = DD.prolong_provider(inner, lcut, lays; backend=KernelAbstractions.CPU(), T=Float64); pnew = DD.prolong_provider(inner, lcut, lays; backend=KernelAbstractions.CPU(), T=Float64)
ro = pold(mk(lcut, nothing; first=true)); rn = pnew(mk(lcut, rand(1:prod(lv[lcut].n), 500); first=true))
for l in lcut+1:L
    n = lv[l].n; sel = sort(unique(rand(1:prod(n), 4000))); ro = pold(mk(l, nothing)); rn = pnew(mk(l, sel))
    M = reshape(ro[1], :, 3); ref = permutedims(M[sel, :])
    @printf("   |ro| %.3e |rn| %.3e V_old %s V_new %s\n", maximum(abs.(ro[1])), maximum(abs.(rn[1])), string(ro[3]), string(rn[3]))
    @printf("level %d: block-wise vs full-level path: max |psi diff| %.3e, V diff %.3e\n", l, maximum(abs.(rn[1] .- ref)), maximum(abs.(rn[3] .- ro[3])))
end
