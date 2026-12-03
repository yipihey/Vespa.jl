# gate: delta_LEV tile cache vs the single-region result; restricted LEV-1 with vs without tiles.  Seam error = cells within 8 of a tile seam; interior = >= 24 from any seam and from the region edge.
using Serialization, Printf, Statistics, Random, ZoomLPT, Panphasia, KernelAbstractions, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const DD = ZoomLPT.DeepDisp; Random.seed!(3); FFTW.set_num_threads(8)
dn, ddir, tdir, l0 = ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4]); backend = length(ARGS) >= 5 && ARGS[5] == "cuda" ? (using CUDA; CUDABackend()) : KernelAbstractions.CPU()
w = DD.KAWork(backend, Float32); P = BL.P
c = BL.bl_context(dn; l_base=l0, order=1, dev_w=w, dev_engine=(backend isa KernelAbstractions.CPU ? nothing : P.Engine(backend)))
d0 = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l0))); tb = deserialize(joinpath(tdir, @sprintf("T%02d.jls", l0)))
ab(A, V) = [Float64.(permutedims(A[:, :, :, k] .+ Float32(V[k]), (3, 2, 1))) for k in 1:3]
ZL = ZoomLPT; Pn = Panphasia; ctx0 = BL.bl_context(dn; l_base=l0, order=1)
noise(ll, np) = (g = Pn.level_geom(ctx0.pm, ll); Tuple(g.n) == Tuple(np) || error("geom"); Pn.level_noise(ctx0.e, g))
rr = ZL.music_conv_fields(dn; backend=KernelAbstractions.CPU(), T=Float64, wait=false, noise, tabs=[DD.read_tf_table(joinpath(dn, "tf1.bin"))], shift=(0, 0, 0)); mm = rr.fields[1]
c.base[l0] = (; delta=[permutedims(mm.levels[l0 - mm.levelmin + 1].fields[:delta], (3, 2, 1))], lo=Tuple(Int.(c.mt.lev[l0].p_abs)), psi=ab(d0.psi, d0.V), psi2=ab(d0.psi2, d0.V2), T=[Float64.(permutedims(tb.T[:, :, :, q], (3, 2, 1))) for q in 1:6])
LV = c.mt.levelmax; l = LV - 1; org = c.mt.lev[LV].p_abs; n = c.mt.lev[LV].p_n
flo = ntuple(a -> org[a] + div(n[a], 2) - 128 + 37, 3); fhi = flo .+ 255                       # 256^3 fine region straddling tile seams (offset 37)
D = c.dev; T = BL.dev_delta_tiled(c, D, LV, flo, fhi); R = BL.dev_fields_region(c, D, LV, flo, fhi, [:delta])[:delta][1]
T = Float64.(Array(T)); R = Float64.(Array(R)); err = abs.(T .- R)
ix = [flo[3]:fhi[3], flo[2]:fhi[2], flo[1]:fhi[1]]; sd(i) = (m = mod(i, BL.TILE); min(m, BL.TILE - m)); N = size(T, 1)
seam = [min(sd(ix[1][i]), sd(ix[2][j]), sd(ix[3][k])) for i in 1:N, j in 1:N, k in 1:N]; edge = [min(i - 1, N - i, j - 1, N - j, k - 1, N - k) for i in 1:N, j in 1:N, k in 1:N]
rms(x) = sqrt(mean(abs2, x)); den = rms(R)
for (nm, msk) in (("interior (>=24 from seams and edge)", (seam .>= 24) .& (edge .>= 24)), ("seam cells (<=8 from a seam, >=24 from edge)", (seam .<= 8) .& (edge .>= 24)))
    @printf("delta_LEV tiled vs single-region, %s: rel rms %.2e, max %.2e / rms(delta) (%d cells)\\n", nm, rms(err[msk]) / den, maximum(err[msk]) / den, count(msk))
end
rel(a, b) = sqrt(sum(rms(x .- y)^2 for (x, y) in zip(a, b)) / sum(rms(y)^2 for y in b))
lo = ntuple(a -> div(flo[a], 2) + 90, 3); hi = lo .+ 63
BL.DELTA_TILES[] = false; t0 = time(); r0 = [Float64.(Array(a)) for a in BL.dev_restricted(c, D, l, lo, hi)]; t0 = time() - t0
BL.DELTA_TILES[] = true; t1 = time(); r1 = [Float64.(Array(a)) for a in BL.dev_restricted(c, D, l, lo, hi)]; t1 = time() - t1
lo2 = lo .+ (64, 0, 0); t2 = time(); r2 = BL.dev_restricted(c, D, l, lo2, lo2 .+ 63); t2 = time() - t2
BL.DELTA_TILES[] = false; r2s = BL.dev_restricted(c, D, l, lo2, lo2 .+ 63)
@printf("restricted LEV-1 psi1 (64^3): tiled vs single-region %.2e ; neighbour block (+64): tiled vs single %.2e ; times single %.1f s, tiled cold %.1f s, tiled neighbour (cache warm) %.1f s ; cached tiles %d\\n", rel(r1, r0), rel([Float64.(Array(a)) for a in r2], [Float64.(Array(a)) for a in r2s]), t0, t1, t2, length(D.ker[(:dtile, LV)]))
