# GPU measure->fix vehicle: gather at level lt over random cells of a cubic region (every block of size B touched), twice (cold: store build + plans + JIT; warm); prints the [BL prof] tables.
# usage: julia -t 32 --project=../p10 bench_blocks.jl <meta dir> <ddchain dir> <lt> <ext> [restricted=0] [reps=2] ; env BL_B / BL_BR / BL_BLOCKTHREADS / BL_NOISE_CPUS ...
using LinearAlgebra, Profile, Serialization, Printf, Statistics, Random, ZoomLPT, Panphasia, KernelAbstractions, FFTW, CUDA
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const DD = ZoomLPT.DeepDisp; Random.seed!(5); FFTW.set_num_threads(4)
dn, ddir, lt, ext = ARGS[1], ARGS[2], parse(Int, ARGS[3]), parse(Int, ARGS[4]); restr = length(ARGS) >= 5 && ARGS[5] == "1"; reps = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 2
DS = 157.7502; BL.HPSCALE[] = DS; be = CUDABackend()
BL.DEV_SYNC[] = be -> (s = CUDA.stream(); while !CUDA.isdone(s); GC.safepoint(); end)
BL.NOISE_PIN[] = R -> CUDA.pin(R)
BL.NOISE_COPY3D[] = (B, R, ix, nb) -> CUDA.unsafe_copy3d!(pointer(B), CUDA.DeviceMemory, pointer(R), CUDA.HostMemory, nb, nb, nb; srcPos=(ix[3], ix[2], ix[1]), srcPitch=size(R, 1) * 4, srcHeight=size(R, 2), dstPitch=nb * 4, dstHeight=nb, async=true)
const CF = CUDA.CUFFT
BL.PLAN_RFFT[] = X -> (T = eltype(X); h = CF.cufftGetPlan(complex(T), T, size(X), (1, 2, 3)); yd = (size(X, 1) ÷ 2 + 1, size(X, 2), size(X, 3)); CF.CuFFTPlan{complex(T),T,CF.CUFFT_FORWARD,false,3,3,Nothing}(h, size(X), yd, (1, 2, 3), nothing))
BL.PLAN_BRFFT[] = (X, d) -> (T = eltype(X); yd = (d, size(X, 2), size(X, 3)); h = CF.cufftGetPlan(real(T), T, yd, (1, 2, 3)); CF.CuFFTPlan{real(T),T,CF.CUFFT_INVERSE,false,3,3,Nothing}(h, size(X), yd, (1, 2, 3), nothing))      # no output/input buffers (those are for ldiv!)
BL.PLAN_EXEC[] = (p, X) -> (p isa CF.CuFFTPlan && p.buffer === nothing && typeof(p).parameters[1] <: Real ? (Y = CuArray{typeof(p).parameters[1]}(undef, p.output_size...); CF.unsafe_execute_trailing!(p, X, Y); Y) : p * X)
BL.PLAN_EXECM[] = (Y, p, X) -> (p isa CF.CuFFTPlan && p.buffer === nothing && typeof(p).parameters[1] <: Real ? (CF.unsafe_execute_trailing!(p, X, Y); Y) : mul!(Y, p, X))
BL.BL_RECLAIM[] = () -> (GC.gc(); CUDA.reclaim())
BL.BL_FREEMEM[] = () -> (hard = CUDA.memory_limits()[2]; fr = Int(CUDA.available_memory()) + Int(CUDA.cached_memory()); hard == 0 ? fr : min(fr, Int(hard) - Int(CUDA.used_memory())))
BL.BL_FREEMEM_HOOK[] = BL.BL_FREEMEM[]; BL.BL_USED_HOOK[] = () -> Int(CUDA.used_memory())
BL.BL_MEMLOG[] = tag -> println("[BL mem] ", tag, ": free ", round(CUDA.available_memory() / 2^30; digits=2), " GiB, pool used ", round(CUDA.used_memory() / 2^30; digits=2), " GiB"); BL.BL_MEMLOG_HOOK[] = BL.BL_MEMLOG[]
w = DD.KAWork(be, Float32); c = BL.bl_context(dn; l_base=22, order=2, dev_w=w, dev_engine=Panphasia.Engine(be)); d0 = deserialize(joinpath(ddir, "L22.jls"))
ab(A, V) = [DS .* Float64.(permutedims(A[:, :, :, k] .+ Float32(V[k]), (3, 2, 1))) for k in 1:3]
psi = ab(d0.psi, d0.V); c.base[22] = (; lo=Tuple(Int.(c.mt.lev[22].p_abs)), psi=psi, psi2=[0.01 .* x for x in psi], T=[0.1 .* psi[1 + (q - 1) % 3] for q in 1:6], delta=[0.1 .* psi[1]])      # timing vehicle: psi2/T of the base are placeholders of the right shape
org = c.mt.lev[lt].p_abs; n = c.mt.lev[lt].p_n; lo = ntuple(a -> org[a] + (n[a] - ext) ÷ 2, 3)
ne = 40000; cells = hcat([[lo[1] + rand(0:ext-1), lo[2] + rand(0:ext-1), lo[3] + rand(0:ext-1)] for _ in 1:ne]...)
let B = parse(Int, get(ENV, "BL_B", "64")), ext_ = BL.block_extents(cells, B), pat = (c.mt.lev[lt].p_abs, c.mt.lev[lt].p_n)
    regs = [BL.block_region(k, B, v[1], v[2], pat) for (k, v) in ext_]; global VOL = sum(prod(r[2] .- r[1] .+ 1) for r in regs)
    println("[bench] ", length(regs), " blocks, region sizes ", sort([maximum(r[2] .- r[1] .+ 1) for r in regs]), ", total cells ", VOL)
end
for r in 1:reps
    r > 1 && get(ENV, "REPROBE", "0") == "1" && empty!(BL.BLOCK_PEAK)
    println("==== rep $r (", r == 1 ? "cold" : "warm", ") level $lt ext $ext restricted=$restr B=", get(ENV, "BL_B", "?")); flush(stdout)
    g0 = Base.gc_num(); t0 = time(); hold = Ref{Any}(nothing); rg() = (hold[] = BL.gather(c, lt, cells; restricted=restr); nothing)
    if r == reps && get(ENV, "PROFILE", "0") == "1"; pr = CUDA.@profile rg(); show(stdout, pr); println(); elseif r == reps && get(ENV, "PROFILE", "0") == "2"; Profile.@profile rg(); Profile.print(stdout; format=:flat, sortedby=:count, mincount=40, noisefloor=2.0, C=false, groupby=:thread); else; rg(); end
    a = hold[][1]; dt = time() - t0; gd = Base.GC_Diff(Base.gc_num(), g0)
    @printf("rep %d: %.1f ns per region cell -> full 192^3 block %.2f s, 384^3 block %.2f s\n", r, 1e9 * dt / VOL, dt / VOL * 192^3, dt / VOL * 384^3)
    @printf("rep %d wall %.1f s ; GC %.1f s (%d collections, %.1f GB allocated on the host) ; psi1 rms %.4e\n", r, dt, gd.total_time / 1e9, gd.pause, gd.allocd / 1e9, sqrt(sum(abs2, a) / length(a))); flush(stdout)
end
