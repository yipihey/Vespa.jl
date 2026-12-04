# the host noise store vs the per-block device path (CPU KA backend, Float32): noise sub-cube vs the per-block noise (rim vs interior), and psi1 / T / psi2 of a block with and without the store.
# usage: julia -t 16 --project=../p10 test_noise_store.jl <meta> <ddchain> <tchain> <l0> <lt> [nblocks=2]
using Serialization, Printf, Statistics, ZoomLPT, Panphasia, KernelAbstractions, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const DD = ZoomLPT.DeepDisp; const P = Panphasia; FFTW.set_num_threads(4)
dn, ddir, tdir, l0, lt = ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4]), parse(Int, ARGS[5]); nbl = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 2
backend = KernelAbstractions.CPU(); w = DD.KAWork(backend, Float32); c = BL.bl_context(dn; l_base=l0, order=2, dev_w=w)
d0 = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l0))); tb = deserialize(joinpath(tdir, @sprintf("T%02d.jls", l0)))
ab(A, V) = [Float64.(permutedims(A[:, :, :, k] .+ Float32(V[k]), (3, 2, 1))) for k in 1:3]
base = (; lo=Tuple(Int.(c.mt.lev[l0].p_abs)), psi=ab(d0.psi, d0.V), psi2=ab(d0.psi2, d0.V2), T=[Float64.(permutedims(tb.T[:, :, :, q], (3, 2, 1))) for q in 1:6]); c.base[l0] = base
org = c.mt.lev[lt].p_abs; n = c.mt.lev[lt].p_n; B = 64
blocks = [(fld(org[1] + div(n[1], 2), B) + i, fld(org[2] + div(n[2], 2), B), fld(org[3] + div(n[3], 2), B)) for i in 0:nbl-1]
rms(x) = sqrt(sum(abs2, x) / length(x)); rel(a, b) = rms(a .- b) / rms(b)
function run(lo)
    hi = lo .+ (B - 1); r1 = BL.dev_fields_region(c, c.dev, lt, lo, hi, [:psi, :T]); r2 = BL.dev_psi2(c, c.dev, lt, lo, hi)
    (Array.(r1[:psi]), Array.(r1[:T]), Array.(r2))
end
los = [(b[1] * B, b[2] * B, b[3] * B) for b in blocks]
BL.NOISE_STORE[] = false; ref = [run(lo) for lo in los]
BL.NOISE_STORE[] = true; acc = BL.noise_plan(c, lt, [(lo, lo .+ (B - 1)) for lo in los], false); println("requested levels: ", sort(collect(keys(acc))), ", hull sizes ", [(l, maximum(v[2] .- v[1] .+ 1)) for (l, v) in sort(collect(acc); by=first)])
t0 = time(); BL.noise_store_ensure!(c, acc); @printf("store build %.1f s\n", time() - t0)
# noise sub-cube of the finest level vs the per-block noise (same cells, own periodic wrap)
nb, cen = BL.noise_geom(c, lt, los[1], (B, B, B)); gl = P.level_geom(c.pm, lt); bs = BL.base_idx(c, lt)
gb = P.LevelGeom(gl.level, gl.level_p, (nb, nb, nb), ntuple(a -> gl.rel[a] + (cen[a] - bs[a]), 3), gl.abs0, gl.per)
Rd = P.level_noise(c.e, gb; Ts=Float32, Tw=Float32); Rs = Array(BL.noise_block(c, c.dev, lt, cen, nb)); h = c.hH
@printf("noise nb=%d: rel diff whole %.2e, interior (>%d from edge) %.2e, rim %.2e\n", nb, rel(Rs, Rd), h, rel(Rs[h+1:end-h, h+1:end-h, h+1:end-h], Rd[h+1:end-h, h+1:end-h, h+1:end-h]),
        rms(Rs .- Rd) / rms(Rd))
new = [run(lo) for lo in los]
for (i, (a, b)) in enumerate(zip(new, ref))
    @printf("block %d: psi1 %.2e  T %.2e  psi2 %.2e  (store vs per-block, rel rms)\n", i, rel(vcat(a[1]...), vcat(b[1]...)), rel(vcat(a[2]...), vcat(b[2]...)), rel(vcat(a[3]...), vcat(b[3]...)))
end
