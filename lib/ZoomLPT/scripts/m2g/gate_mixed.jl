# Step 3: mixed-precision MG (Float64 u/residual, Float32 correction V-cycle) vs the Float64 FAS solve, small reference (levels 7..16), resident hierarchy.
#   julia gate_mixed.jl <ref dump dir> [lpt=1|2]
include(joinpath(@__DIR__, "p2_common.jl"))
using KernelAbstractions, CUDA
refdir = ARGS[1]; LPT = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 1
be = CUDABackend(); geo = read_meta(refdir); ftag = LPT == 1 ? "f" : "src2"
spin(be) = (s = CUDA.stream(); while !CUDA.isdone(s); end)
function run(mixed)
    mg = MG_.make_mg(be, Float64, 7, 16, geo)
    for L in 7:16; MG_.set_f!(mg, L, readref(refdir, ftag, L, geo[L])); end
    m32 = mixed ? MG_.make_mg(be, Float32, 7, 16, geo) : nothing
    t = time()
    ns = mixed ? MG_.solve_mixed!(mg, m32; syncf=spin) : MG_.solve!(mg; syncf=spin)
    KernelAbstractions.synchronize(be); t = time() - t
    return ns, t, [Float64.(Array(mg.u[L+1])) for L in 7:16]
end
ref = run(false); mix = run(true)
println("Float64: cycles ", ref[1], " wall ", ref[2], " | mixed: cycles ", mix[1], " wall ", mix[2])
for (i, L) in enumerate(7:16)
    g = geo[L]; a = ref[3][i][NB+1:NB+g.n[3], NB+1:NB+g.n[2], NB+1:NB+g.n[1]]; b = mix[3][i][NB+1:NB+g.n[3], NB+1:NB+g.n[2], NB+1:NB+g.n[1]]
    d = a .- b; dm = d .- sum(d) / length(d); am = a .- sum(a) / length(a)
    gx(A) = (A[:, :, 3:end] .- A[:, :, 1:end-2]) ./ 2
    @printf("  L%02d u rel rms (mixed vs Float64) %.3e | mean-removed %.3e (mean diff %.3e, |u| %.3e) | d/dx central %.3e\n", L, sqrt(sum(abs2, d) / sum(abs2, a)), sqrt(sum(abs2, dm) / sum(abs2, am)), sum(d) / length(d), sqrt(sum(abs2, a) / length(a)), sqrt(sum(abs2, gx(a) .- gx(b)) / sum(abs2, gx(a))))
end
