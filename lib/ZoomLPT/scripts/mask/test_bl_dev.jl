# R7: the KernelAbstractions block-local recursion (blocklocal_dev.jl) vs the host Float64 version: psi1, T, psi2 of a 64^3 block, base L18 -> target level.  T = Float64 (algebraic equality) and Float32 (production precision).
using Serialization, Printf, Statistics, ZoomLPT, Panphasia, KernelAbstractions, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const DD = ZoomLPT.DeepDisp; const P = Panphasia; FFTW.set_num_threads(4)
dn, ddir, tdir, l0, lt = ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4]), parse(Int, ARGS[5]); backend = length(ARGS) >= 6 && ARGS[6] == "cuda" ? (using CUDA; CUDABackend()) : KernelAbstractions.CPU()
function mk(T); w = DD.KAWork(backend, T); c = BL.bl_context(dn; l_base=l0, order=2, dev_w=w, dev_engine=(backend isa KernelAbstractions.CPU ? nothing : P.Engine(backend))); c; end
d0 = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l0))); tb = deserialize(joinpath(tdir, @sprintf("T%02d.jls", l0)))
ab(A, V) = [Float64.(permutedims(A[:, :, :, c] .+ Float32(V[c]), (3, 2, 1))) for c in 1:3]
base = (; lo=Tuple(Int.(BL.P.level_geom(BL.P.music_meta(dn), l0).rel .* 0 .+ 0)), psi=ab(d0.psi, d0.V), psi2=ab(d0.psi2, d0.V2), T=[Float64.(permutedims(tb.T[:, :, :, q], (3, 2, 1))) for q in 1:6])
ch = BL.bl_context(dn; l_base=l0, order=2); base = merge(base, (; lo=Tuple(Int.(ch.mt.lev[l0].p_abs)))); ch.base[l0] = base
org = ch.mt.lev[lt].p_abs; n = ch.mt.lev[lt].p_n; lo = ntuple(a -> org[a] + div(n[a], 2) - 32, 3); hi = lo .+ 63
nrm(x) = sqrt(mean(abs2, x)); rel(a, b) = sqrt(sum(nrm(x .- y)^2 for (x, y) in zip(a, b)) / sum(nrm(y)^2 for y in b))
t0 = time(); h1 = BL.fields_region(ch, lt, lo, hi, [:psi, :T]); th1 = time() - t0; t0 = time(); h2 = BL.psi2_region(ch, lt, lo, hi); th2 = time() - t0
@printf("host: psi1+T %.1f s, psi2 %.1f s\n", th1, th2)
for T in (Float64, Float32)
    cd = mk(T); cd.base[l0] = base
    for (nm, f) in (("warm", () -> BL.dev_fields_region(cd, cd.dev, lt, lo, hi, [:psi, :T])),)
        t0 = time(); r = f(); tw = time() - t0
    end
    t0 = time(); r1 = BL.dev_fields_region(cd, cd.dev, lt, lo, hi, [:psi, :T]); t1 = time() - t0; t0 = time(); r2 = BL.dev_psi2(cd, cd.dev, lt, lo, hi); t2 = time() - t0
    a1 = [Float64.(Array(x)) for x in r1[:psi]]; aT = [Float64.(Array(x)) for x in r1[:T]]; a2 = [Float64.(Array(x)) for x in r2]
    @printf("device-path %s: psi1 %.2e  T %.2e  psi2 %.2e (rel rms vs host Float64) ; psi1+T %.2f s, psi2 %.2f s\n", string(T), rel(a1, h1[:psi]), rel(aT, h1[:T]), rel(a2, h2), t1, t2)
end
