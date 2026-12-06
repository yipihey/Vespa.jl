# blocked wavefront GS (:blk) must be bit-identical to the diagonal-plane wavefront (:wave): solve the L16 reference with both, Float64, compare u of every level (max |diff|).
include(joinpath(@__DIR__, "p2_common.jl"))
using KernelAbstractions, CUDA
refdir = ARGS[1]; be = CUDABackend(); geo = read_meta(refdir)
spin(be) = (s = CUDA.stream(); while !CUDA.isdone(s); end)
function run(sm, T)
    MG_.SMOOTHER[] = sm; mg = MG_.make_mg(be, T, 7, 16, geo)
    for L in 7:16; MG_.set_f!(mg, L, readref(refdir, "f", L, geo[L])); end
    ns = MG_.solve!(mg; syncf=spin); KernelAbstractions.synchronize(be); (ns, [Array(mg.u[L+1]) for L in 7:16])
end
for T in (Float64,)
    a = run(:wave, T); b = run(:blk, T)
    @printf("%s: cycles wave %s blk %s ; max |u_wave - u_blk| over all levels = %.3e (max |u| %.3e)\n", T, string(a[1]), string(b[1]), maximum(maximum(abs.(x .- y)) for (x, y) in zip(a[2], b[2])), maximum(maximum(abs.(x)) for x in a[2]))
end
