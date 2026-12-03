# R7: the restricted L(LEV-1) of the block-local path vs the dense chain's restricted level (meta22: LEV = 22, LEV-1 = 21, base L18).
# usage: julia -t 16 --project=../p10 test_restricted.jl <meta dir> <dd_chain dir> <TDIR> <l_base> [VEL=1 for the filtered chain]
using Serialization, Printf, Statistics, Random, ZoomLPT, Panphasia, KernelAbstractions, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const DD = ZoomLPT.DeepDisp; const ZL = ZoomLPT; const P = Panphasia; Random.seed!(2)
dn, ddir, tdir, l0 = ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4]); FFTW.set_num_threads(8)
ctx = BL.bl_context(dn; l_base=l0, order=1); LV = ctx.mt.levelmax; l = LV - 1
d0 = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l0))); tb = deserialize(joinpath(tdir, @sprintf("T%02d.jls", l0)))
noise(ll, np) = (g = P.level_geom(ctx.pm, ll); Tuple(g.n) == Tuple(np) || error("geom"); P.level_noise(ctx.e, g))
r = ZL.music_conv_fields(dn; backend=KernelAbstractions.CPU(), T=Float64, wait=false, noise, tabs=[DD.read_tf_table(joinpath(dn, "tf1.bin"))], shift=(0, 0, 0)); m = r.fields[1]
dl0 = m.levels[l0 - m.levelmin + 1].fields[:delta]
ab(A, V) = [Float64.(permutedims(A[:, :, :, c] .+ Float32(V[c]), (3, 2, 1))) for c in 1:3]
ctx.base[l0] = (; lo=Tuple(Int.(ctx.mt.lev[l0].p_abs)), psi=ab(d0.psi, d0.V), psi2=ab(d0.psi2, d0.V2), T=[Float64.(permutedims(tb.T[:, :, :, q], (3, 2, 1))) for q in 1:6], delta=[permutedims(dl0, (3, 2, 1))])
dd = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l))); n = dd.n; org = ctx.mt.lev[l].p_abs
lo = ntuple(a -> org[a] + div(n[a], 2) - 32 + rand(-20:20), 3); hi = lo .+ 63
ix = ntuple(a -> lo[a] - org[a] + 1, 3); ref = [Float64.(permutedims(dd.psi[:, :, :, c] .+ Float32(dd.V[c]), (3, 2, 1)))[ix[3]:ix[3]+63, ix[2]:ix[2]+63, ix[1]:ix[1]+63] for c in 1:3]
nrm(x) = sqrt(mean(abs2, x)); mrm(x) = x .- mean(x); rel(a, b) = sqrt(sum(nrm(mrm(x) .- mrm(y))^2 for (x, y) in zip(a, b)) / sum(nrm(mrm(y))^2 for y in b))
t0 = time(); un = BL.fields_region(ctx, l, lo, hi, [:psi])[:psi]; t1 = time(); rs = BL.restricted_psi_region(ctx, l, lo, hi); t2 = time()
cdv = BL.bl_context(dn; l_base=l0, order=1, dev_w=DD.KAWork(KernelAbstractions.CPU(), Float32)); cdv.base[l0] = ctx.base[l0]
t3 = time(); rd = [Float64.(Array(a)) for a in BL.dev_restricted(cdv, cdv.dev, l, lo, hi)]; t4 = time()
@printf("device path (KA CPU, Float32) restricted vs host restricted: %.2e rel rms ; %.0f s (host %.0f s)\n", rel(rd, rs), t4 - t3, t2 - t1)
@printf("L%d (= LEV-1, restricted in the dense chain), B=64: unrestricted local vs dense %.3e (%.0f s) | restricted local vs dense %.3e (%.0f s) ; offsets (mean diff / rms): unrestricted %.2e restricted %.2e\n", l, rel(un, ref), t1 - t0, rel(rs, ref), t2 - t1,
        sqrt(sum(abs2, [mean(un[d] .- ref[d]) for d in 1:3])) / sqrt(sum(nrm(mrm(y))^2 for y in ref)), sqrt(sum(abs2, [mean(rs[d] .- ref[d]) for d in 1:3])) / sqrt(sum(nrm(mrm(y))^2 for y in ref)))
