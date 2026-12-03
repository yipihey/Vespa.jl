# restricted LEV-1: cost split and accuracy vs (Poisson halo gr, kernel half-width Sr).  Uses test_restricted.jl's set-up (needs the final delta of the base level).
using Serialization, Printf, Statistics, Random, ZoomLPT, Panphasia, KernelAbstractions, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const DD = ZoomLPT.DeepDisp; const ZL = ZoomLPT; const P = Panphasia; Random.seed!(2); FFTW.set_num_threads(8)
dn, ddir, tdir, l0 = ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4])
ctx0 = BL.bl_context(dn; l_base=l0, order=1); LV = ctx0.mt.levelmax; l = LV - 1
d0 = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l0))); tb = deserialize(joinpath(tdir, @sprintf("T%02d.jls", l0)))
noise(ll, np) = (g = P.level_geom(ctx0.pm, ll); Tuple(g.n) == Tuple(np) || error("geom"); P.level_noise(ctx0.e, g))
r = ZL.music_conv_fields(dn; backend=KernelAbstractions.CPU(), T=Float64, wait=false, noise, tabs=[DD.read_tf_table(joinpath(dn, "tf1.bin"))], shift=(0, 0, 0)); m = r.fields[1]
ab(A, V) = [Float64.(permutedims(A[:, :, :, c] .+ Float32(V[c]), (3, 2, 1))) for c in 1:3]
base = (; lo=Tuple(Int.(ctx0.mt.lev[l0].p_abs)), psi=ab(d0.psi, d0.V), psi2=ab(d0.psi2, d0.V2), T=[Float64.(permutedims(tb.T[:, :, :, q], (3, 2, 1))) for q in 1:6], delta=[permutedims(m.levels[l0 - m.levelmin + 1].fields[:delta], (3, 2, 1))])
dd = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l))); n = dd.n; org = ctx0.mt.lev[l].p_abs
lo = ntuple(a -> org[a] + div(n[a], 2) - 32 + rand(-20:20), 3); hi = lo .+ 63; ix = ntuple(a -> lo[a] - org[a] + 1, 3)
ref = [Float64.(permutedims(dd.psi[:, :, :, c] .+ Float32(dd.V[c]), (3, 2, 1)))[ix[3]:ix[3]+63, ix[2]:ix[2]+63, ix[1]:ix[1]+63] for c in 1:3]
nrm(x) = sqrt(mean(abs2, x)); mrm(x) = x .- mean(x); rel(a, b) = sqrt(sum(nrm(mrm(x) .- mrm(y))^2 for (x, y) in zip(a, b)) / sum(nrm(mrm(y))^2 for y in b))
w = DD.KAWork(KernelAbstractions.CPU(), Float32)
for (gr, Sr) in ((32, 48), (24, 32), (16, 24), (16, 16), (12, 12))
    c = BL.bl_context(dn; l_base=l0, order=1, dev_w=w, Sr=Sr, gr=gr); c.base[l0] = base
    BL.dev_restricted(c, c.dev, l, lo, hi)                                    # warm
    t0 = time(); x = BL.dev_restricted(c, c.dev, l, lo, hi); t = time() - t0; xs = [Float64.(Array(a)) for a in x]
    @printf("restricted gr=%d Sr=%d: coarse region %d^3 (fine %d^3 delta block): vs dense L%d %.2e ; %.1f s (KA CPU Float32)\n", gr, Sr, 64 + 2 * (gr + Sr), 2 * (64 + 2 * (gr + Sr)), l, rel(xs, ref), t)
end
c = BL.bl_context(dn; l_base=l0, order=1, dev_w=w); c.base[l0] = base; d = c.dev
n_ = 64; g = c.gr; S = c.Sr; elo = lo .- (g + S); ehi = hi .+ (g + S); flo, fhi = BL.cubify(2 .* elo, 2 .* ehi .+ 1)
t(f, s) = (f(); t0 = time(); r = f(); @printf("  cost split: %-46s %.2f s\n", s, time() - t0); r)
t(() -> BL.dev_fields_region(c, d, l + 1, flo, fhi, [:delta]), "delta_LEV on the fine region (recursion + HP block)")
nbx = maximum(fhi .- flo .+ 1) + 64; gl = P.level_geom(c.pm, l + 1); gb = P.LevelGeom(gl.level, gl.level_p, (nbx, nbx, nbx), ntuple(a -> gl.rel[a] + (flo[a] - 32 - BL.base_idx(c, l + 1)[a]), 3), gl.abs0, gl.per)
t(() -> P.level_noise(d.eng, gb), "  of which PANPHASIA noise block $(nbx)^3")
