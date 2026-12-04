# restricted-level sharing between chains: the second chain (growth filter) reuses the host-cached (1-b)D box; results must be identical to the unshared computation.  usage: julia -t 8 --project=../p10 test_restr_share.jl <meta> <ddchain> <TDIR> <l0>
using Serialization, Printf, Statistics, ZoomLPT, Panphasia, KernelAbstractions, FFTW, Random
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const DD = ZoomLPT.DeepDisp; const ZL = ZoomLPT; const P = Panphasia; Random.seed!(2); FFTW.set_num_threads(8)
dn, ddir, tdir, l0 = ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4]); w = DD.KAWork(KernelAbstractions.CPU(), Float32)
c0 = BL.bl_context(dn; l_base=l0, order=1); noise(ll, np) = (g = P.level_geom(c0.pm, ll); Tuple(g.n) == Tuple(np) || error("geom"); P.level_noise(c0.e, g))
r = ZL.music_conv_fields(dn; backend=KernelAbstractions.CPU(), T=Float64, wait=false, noise, tabs=[DD.read_tf_table(joinpath(dn, "tf1.bin"))], shift=(0, 0, 0)); m = r.fields[1]
d0 = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l0))); tb = deserialize(joinpath(tdir, @sprintf("T%02d.jls", l0)))
ab(A, V) = [Float64.(permutedims(A[:, :, :, k] .+ Float32(V[k]), (3, 2, 1))) for k in 1:3]
base = (; delta=[permutedims(m.levels[l0 - m.levelmin + 1].fields[:delta], (3, 2, 1))], lo=Tuple(Int.(c0.mt.lev[l0].p_abs)), psi=ab(d0.psi, d0.V), psi2=ab(d0.psi2, d0.V2), T=[Float64.(permutedims(tb.T[:, :, :, q], (3, 2, 1))) for q in 1:6])
filt = k -> 1.0 + 0.1 * exp(-k / 300)
c1 = BL.bl_context(dn; l_base=l0, order=1, dev_w=w); c1.base[l0] = base; c2 = BL.bl_context(dn; l_base=l0, order=1, filt=filt, dev_w=w); c2.base[l0] = base
LV = c1.mt.levelmax; l = LV - 1; org = c1.mt.lev[l].p_abs; n = c1.mt.lev[l].p_n; lo = ntuple(a -> org[a] + div(n[a], 2) - 32, 3); hi = lo .+ 63
f(a) = [Float64.(Array(x)) for x in a]
BL.RESTR_SHARE[] = true; empty!(BL.RESTR_CACHE); empty!(BL.RESTR_ORDER)
t1 = @elapsed r1 = f(BL.dev_restricted(c1, c1.dev, l, lo, hi)); t2 = @elapsed r2s = f(BL.dev_restricted(c2, c2.dev, l, lo, hi))
BL.RESTR_SHARE[] = false; t3 = @elapsed r2d = f(BL.dev_restricted(c2, c2.dev, l, lo, hi))
@printf("restricted block: chain 1 (fills the cache) %.1f s ; chain 2 with the shared (1-b)D %.1f s ; chain 2 unshared %.1f s ; max |shared - unshared| = %.3e ; cache entries %d\\n", t1, t2, t3, maximum(maximum(abs.(a .- b)) for (a, b) in zip(r2s, r2d)), length(BL.RESTR_CACHE))
