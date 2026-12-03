# R7: stage profile of the device block path (psi1+T of one 64^3 block, base -> target), device-synchronised.  usage: julia prof_dev.jl <meta> <ddchain> <TDIR> <l_base> <lt> [cuda]
using Serialization, Printf, Statistics, ZoomLPT, Panphasia, KernelAbstractions, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const DD = ZoomLPT.DeepDisp; const P = Panphasia; FFTW.set_num_threads(4)
dn, ddir, tdir, l0, lt = ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4]), parse(Int, ARGS[5]); backend = length(ARGS) >= 6 && ARGS[6] == "cuda" ? (using CUDA; CUDABackend()) : KernelAbstractions.CPU()
w = DD.KAWork(backend, Float32); c = BL.bl_context(dn; l_base=l0, order=1, dev_w=w, dev_engine=(backend isa KernelAbstractions.CPU ? nothing : P.Engine(backend)))
d0 = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l0))); tb = deserialize(joinpath(tdir, @sprintf("T%02d.jls", l0)))
ab(A, V) = [Float64.(permutedims(A[:, :, :, k] .+ Float32(V[k]), (3, 2, 1))) for k in 1:3]
c.base[l0] = (; lo=Tuple(Int.(c.mt.lev[l0].p_abs)), psi=ab(d0.psi, d0.V), psi2=ab(d0.psi2, d0.V2), T=[Float64.(permutedims(tb.T[:, :, :, q], (3, 2, 1))) for q in 1:6])
org = c.mt.lev[lt].p_abs; n = c.mt.lev[lt].p_n; lo = ntuple(a -> org[a] + div(n[a], 2) - 32, 3); hi = lo .+ 63
cfgs = [("before: Float64 host noise, no plan cache", false, false), ("noise32 only", true, false), ("fft cache + batched brfft only", false, true), ("after: device Float32 noise + plan cache", true, true), ("after + separable interp", true, true, true), ("after + separable interp + cell cache", true, true, true, true), ("... + base fields on device", true, true, true, true, true), ("... + spectral conv", true, true, true, true, true, true)]
lo2 = lo .+ (64, 0, 0)
for rep in 1:2, cfg in cfgs
    nm, n32, fc = cfg[1:3]; BL.INTERP_SEP[] = length(cfg) > 3; BL.CELL_CACHE[] = length(cfg) > 4; BL.BASE_DEV[] = length(cfg) > 5; BL.CONV_SPEC[] = length(cfg) > 6
    BL.NOISE32[] = n32; BL.FFTCACHE[] = fc; BL.BL_PROF[] = nothing
    BL.dev_fields_region(c, c.dev, lt, lo, hi, [:psi, :T])                                          # warm this configuration (compile, plans)
    BL.BL_PROF[] = Dict{String,Float64}(); KernelAbstractions.synchronize(backend); t0 = time()
    r = BL.dev_fields_region(c, c.dev, lt, lo2, lo2 .+ 63, [:psi, :T]); KernelAbstractions.synchronize(backend); tot = time() - t0
    rep == 2 || continue
    @printf("[%s] total %.3f s (psi1+T, one 64^3 block, %d levels above base)\n", nm, tot, lt - l0)
    for (k, v) in sort(collect(BL.BL_PROF[]); by=x -> -x[2]); @printf("   %-44s %7.3f s  %5.1f %%\n", k, v, 100v / tot); end
    @printf("   %-44s %7.3f s  %5.1f %%\n", "untimed (allocation, launches, host)", tot - sum(values(BL.BL_PROF[])), 100 * (tot - sum(values(BL.BL_PROF[]))) / tot)
end
BL.NOISE32[] = true; BL.FFTCACHE[] = true
BL.INTERP_SEP[] = false; ra = BL.dev_fields_region(c, c.dev, lt, lo, hi, [:psi, :T]); BL.INTERP_SEP[] = true; rb = BL.dev_fields_region(c, c.dev, lt, lo, hi, [:psi, :T])
rms(x) = sqrt(mean(abs2, Float64.(Array(x)))); @printf("separable vs 512-tap interp: psi1 rel rms %.2e, T %.2e\n", sqrt(sum(rms(a .- b)^2 for (a, b) in zip(ra[:psi], rb[:psi])) / sum(rms(a)^2 for a in ra[:psi])), sqrt(sum(rms(a .- b)^2 for (a, b) in zip(ra[:T], rb[:T])) / sum(rms(a)^2 for a in ra[:T])))
BL.BASE_DEV[] = true; BL.INTERP_SEP[] = true; BL.CELL_CACHE[] = false; rc0 = BL.dev_fields_region(c, c.dev, lt, lo, hi, [:psi, :T]); BL.CELL_CACHE[] = true; rc1 = BL.dev_fields_region(c, c.dev, lt, lo, hi, [:psi, :T])
@printf("cell cache vs uncached (Float32 noise): max |psi1 diff| %.3e, max |T diff| %.3e (0 = bit-identical)\n", maximum(maximum(abs.(Array(a) .- Array(b))) for (a, b) in zip(rc0[:psi], rc1[:psi])), maximum(maximum(abs.(Array(a) .- Array(b))) for (a, b) in zip(rc0[:T], rc1[:T])))
nt = sum(length(v.tiles) for (k, v) in c.dev.ker if k isa Tuple && k[1] === :ctiles; init=0); @printf("cell tiles cached: %d (%.2f GB device)\n", nt, nt * 9 * 64^3 * 4 / 2^30)
BL.BASE_DEV[] = true; BL.CONV_SPEC[] = false; rd0 = BL.dev_fields_region(c, c.dev, lt, lo, hi, [:psi, :T]); BL.CONV_SPEC[] = true; rd1 = BL.dev_fields_region(c, c.dev, lt, lo, hi, [:psi, :T])
@printf("spectral vs direct conv: psi1 rel rms %.2e, T %.2e\n", sqrt(sum(rms(a .- b)^2 for (a, b) in zip(rd0[:psi], rd1[:psi])) / sum(rms(a)^2 for a in rd0[:psi])), sqrt(sum(rms(a .- b)^2 for (a, b) in zip(rd0[:T], rd1[:T])) / sum(rms(a)^2 for a in rd0[:T])))
