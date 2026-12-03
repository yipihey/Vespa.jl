# R7 integration test (CPU): the P17_BLOCKLOCAL chain as prepare17 builds it, on the 22-level hierarchy: music_conv_fields(lmax_conv = l_base) -> dense KA provider (CPU backend, Float64) with the base export
# -> bl_provider above the base; gathered (psi1', psi2', V, V2) at random cells of levels l_base+1..LEV vs the saved dense chain (dd_chain.jl).  The restricted LEV-1 is used at L(LEV-1).
using Serialization, Printf, Statistics, Random, ZoomLPT, Panphasia, KernelAbstractions, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const DD = ZoomLPT.DeepDisp; const ZL = ZoomLPT; const P = Panphasia; Random.seed!(9); FFTW.set_num_threads(8)
dn, ddir, lb, ne = ARGS[1], ARGS[2], parse(Int, ARGS[3]), parse(Int, ARGS[4]); pm = P.music_meta(dn); e = P.Engine(KernelAbstractions.CPU()); L = 16384.0
noise(l, np) = (g = P.level_geom(pm, l); Tuple(g.n) == Tuple(np) || error("geom"); P.level_noise(e, g))
r = ZL.music_conv_fields(dn; backend=KernelAbstractions.CPU(), T=Float64, wait=false, noise, tabs=[DD.read_tf_table(joinpath(dn, "tf1.bin"))], shift=(0, 0, 0), lmax_conv=lb); m = r.fields[1]
lays = [(lev.level, Int64.(ZL.music_true_start(m, lev.level)), lev.n) for lev in m.levels]
dd22 = deserialize(joinpath(ddir, @sprintf("L%02d.jls", m.levelmax))); q_ref = dd22.q_ref
ctx = BL.bl_context(dn; l_base=lb, order=2); inner = DD.deepdisp_provider_ka(lays; order=2, backend=KernelAbstractions.CPU(), T=Float64, export_level=lb, export_cb=BL.bl_capture_ka(ctx))
prov = BL.bl_provider(inner, ctx)
nrm(x) = sqrt(mean(abs2, x)); mm(x) = x .- mean(x, dims=2)
for (il, lev) in enumerate(m.levels)
    l = lev.level; dx = L / 2.0^l; n = lev.n
    ld = (; level=l, dx, n, start=Int64.(ZL.music_true_start(m, l)), shift=m.shift, boxlength=L, delta=haskey(lev.fields, :delta) ? ZL.music_delta(lev, 1.0) : nothing, q_ref, D=1.0, order=2, first=il == 1)
    if l <= lb; t0 = time(); prov(ld); @printf("  dense level %d: %.0f s\n", l, time() - t0); flush(stdout); continue; end
    dd = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l))); ctr = ntuple(a -> div(n[a], 2), 3); lo = ntuple(a -> ctr[a] - 24, 3)
    sel = Int64[]; while length(sel) < ne; push!(sel, lo[1] + rand(0:47) + n[1] * (lo[2] + rand(0:47) + n[2] * (lo[3] + rand(0:47))) + 1); end; sel = unique(sel)
    t0 = time(); res = prov(merge(ld, (; sel))); tt = time() - t0
    ref1 = Float64.(permutedims(reshape(dd.psi, :, 3)[sel, :])); ref2 = Float64.(permutedims(reshape(dd.psi2, :, 3)[sel, :]))
    @printf("L%d%s: psi1' %.2e (mean-removed %.2e) | psi2' %.2e (mean-removed %.2e) | V diff %.2e V2 diff %.2e  (%.0f s, %d cells)\n", l, l == m.levelmax - 1 ? " (LEV-1 restricted)" : "", nrm(res[1] .- ref1) / nrm(ref1), nrm(mm(res[1]) .- mm(ref1)) / nrm(mm(ref1)),
            nrm(res[2] .- ref2) / nrm(ref2), nrm(mm(res[2]) .- mm(ref2)) / nrm(mm(ref2)), nrm(res[3] .- dd.V), nrm(res[4] .- dd.V2), tt, length(sel)); flush(stdout)
end
