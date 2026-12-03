using Serialization, Printf, Statistics, ZoomLPT, Panphasia, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const P = Panphasia; const DD = ZoomLPT.DeepDisp; FFTW.set_num_threads(1)
dn, ddir, tdir, l0 = ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4]); ctx = BL.bl_context(dn; l_base=l0, order=2)
d0 = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l0))); tb = deserialize(joinpath(tdir, @sprintf("T%02d.jls", l0)))
ab(A, V) = [Float64.(permutedims(A[:, :, :, c] .+ Float32(V[c]), (3, 2, 1))) for c in 1:3]
ctx.base[l0] = (; lo=Tuple(Int.(ctx.mt.lev[l0].p_abs)), psi=ab(d0.psi, d0.V), psi2=ab(d0.psi2, d0.V2), T=[Float64.(permutedims(tb.T[:, :, :, q], (3, 2, 1))) for q in 1:6])
l = l0 + 1; org = ctx.mt.lev[l].p_abs; n = ctx.mt.lev[l].p_n; lo = ntuple(a -> org[a] + div(n[a], 2) - 32, 3); hi = lo .+ 63
gl = P.level_geom(ctx.pm, l); bs = BL.base_idx(ctx, l); nb = 128; cen = ntuple(a -> lo[a] - 32, 3)
gb = P.LevelGeom(gl.level, gl.level_p, (nb, nb, nb), ntuple(a -> gl.rel[a] + (cen[a] - bs[a]), 3), gl.abs0, gl.per)
t(f, s) = (f(); t0 = time(); r = f(); @printf("  %-40s %.2f s\n", s, time() - t0); r)
R = t(() -> P.level_noise(ctx.e, gb), "PANPHASIA noise block 128^3 (CPU engine)")
t(() -> BL.hp_multi(ctx, R, l, [:psi]), "hp_multi psi (1 FFT + 3 iFFT + per-mode)")
t(() -> BL.hp_multi(ctx, R, l, [:T]), "hp_multi T (6 comps)")
pf = BL.fields_region(ctx, l0, ntuple(a -> fld(lo[a], 2) - 3 - 48, 3), ntuple(a -> fld(lo[a], 2) - 3 - 48, 3) .+ 160, [:psi])[:psi]
t(() -> BL.lowpass(ctx, pf, l, lo, (64, 64, 64)), "lowpass (3 x separable conv + interp8) x3 comps")
t(() -> BL.fields_region(ctx, l, lo, hi, [:psi]), "fields_region psi  (block 64^3, 1 level)")
t(() -> BL.psi2_region(ctx, l, lo, hi), "psi2_region (block 64^3, 1 level)")
