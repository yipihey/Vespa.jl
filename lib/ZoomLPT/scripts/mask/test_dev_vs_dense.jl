# R7: psi1 of 64^3 blocks from the block-local paths (host, device with each speed toggle off in turn) against the DENSE chain level, real spliced hierarchy.
# usage: julia -t 8 --project=../p10 test_dev_vs_dense.jl <meta> <ddchain dir> <l0> <lt> [nblocks=3] [cuda] ; error = rms(mean-removed difference)/rms(mean-removed dense)
using Serialization, Printf, Statistics, Random, ZoomLPT, Panphasia, KernelAbstractions, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const DD = ZoomLPT.DeepDisp; const P = Panphasia; Random.seed!(7); FFTW.set_num_threads(4)
dn, ddir, l0, lt = ARGS[1], ARGS[2], parse(Int, ARGS[3]), parse(Int, ARGS[4]); nbl = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 3
backend = length(ARGS) >= 6 && ARGS[6] == "cuda" ? (using CUDA; CUDABackend()) : KernelAbstractions.CPU()
DS = parse(Float64, get(ENV, "DSCALE", "157.7502")); BL.HPSCALE[] = DS      # production convention: the dense chain is fed delta/D, so psi is DSCALE = 1/D times the D = 1 chains' (DSCALE=1 reproduces the old D = 1 test)
VEL = get(ENV, "VEL", "0") == "1"; filt = nothing; sfx = ""
if VEL
    include(joinpath(@__DIR__, "..", "p13b", "lin13.jl")); const SPm = ZoomLPT.Species; bgl, ltl = load_lin13(); a0 = 0.004975124378109453
    rcv = k -> SPm.class_ratio(ltl, :Gc, :dc, min(k, 2.6e4), a0); rinfv = rcv(2.6e4); LKS = collect(range(log(1e-3), log(2.6e4); length=3000)); VAL = [rcv(exp(x)) / rinfv for x in LKS]
    filt = k -> (u = (log(clamp(k, 1e-3, 2.6e4)) - LKS[1]) / (LKS[2] - LKS[1]); i = clamp(floor(Int, u) + 1, 1, length(LKS) - 1); f = u - (i - 1); (1 - f) * VAL[i] + f * VAL[i+1]); sfx = "_vel"
end
Sf = VEL ? 64 : 48
w = DD.KAWork(backend, Float32); c = BL.bl_context(dn; l_base=l0, order=1, filt=filt, S=Sf, dev_w=w, dev_engine=(backend isa KernelAbstractions.CPU ? nothing : P.Engine(backend))); ch = BL.bl_context(dn; l_base=l0, order=1, filt=filt, S=Sf)
d0 = deserialize(joinpath(ddir, @sprintf("L%02d%s.jls", l0, sfx))); dd = deserialize(joinpath(ddir, @sprintf("L%02d%s.jls", lt, sfx)))
ab(A, V) = [DS .* Float64.(permutedims(A[:, :, :, k] .+ Float32(V[k]), (3, 2, 1))) for k in 1:3]
bs = (; lo=Tuple(Int.(c.mt.lev[l0].p_abs)), psi=ab(d0.psi, d0.V), psi2=(d0.psi2 === nothing ? Vector{Array{Float64,3}}() : ab(d0.psi2, d0.V2)), T=Vector{Array{Float64,3}}()); c.base[l0] = bs; ch.base[l0] = bs
org = c.mt.lev[lt].p_abs; n = dd.n
refall = ab(dd.psi, dd.V)
BS = parse(Int, get(ENV, "BS", "64")); nrm(x) = sqrt(mean(abs2, x)); mrm(x) = x .- mean(x); rel(a, b) = sqrt(sum(nrm(mrm(x) .- mrm(y))^2 for (x, y) in zip(a, b)) / sum(nrm(mrm(y))^2 for y in b))
blocks = [ntuple(a -> org[a] + div(n[a], 2) - BS ÷ 2 + rand(-(BS < 100 ? 24 : 8):(BS < 100 ? 24 : 8)), 3) for _ in 1:nbl]
ixr(lo) = ntuple(a -> lo[a] - org[a] + 1, 3)
refs = [[r[ixr(lo)[3]:ixr(lo)[3]+BS-1, ixr(lo)[2]:ixr(lo)[2]+BS-1, ixr(lo)[1]:ixr(lo)[1]+BS-1] for r in refall] for lo in blocks]
function run(nm, f)
    errs = Float64[]; t0 = time()
    for (lo, ref) in zip(blocks, refs); est = f(lo); push!(errs, rel([Float64.(Array(a)) for a in est], ref)); end
    @printf("%-40s per-block rel error vs dense L%d: %s   (mean %.2e, %.1f s)\n", nm, lt, join([@sprintf("%.2e", e) for e in errs], " "), mean(errs), time() - t0)
end
run("host path (Float64)", lo -> BL.fields_region(ch, lt, lo, lo .+ (BS - 1), [:psi])[:psi])
devf(lo) = BL.dev_fields_region(c, c.dev, lt, lo, lo .+ (BS - 1), [:psi])[:psi]
function allset(; n32=true, cc=true, fs=true, cs=true, sep=true, bd=true, fc=true); BL.NOISE32[] = n32; BL.CELL_CACHE[] = cc; BL.CONV_SPEC[] = cs; BL.INTERP_SEP[] = sep; BL.BASE_DEV[] = bd; BL.FFTCACHE[] = fc; end
allset(); run("device, all toggles ON (production)", devf)
BS > 100 && exit()
allset(n32=false); run("device, BL_NOISE32=0", devf)
allset(cc=false); run("device, BL_CELLCACHE=0", devf)
allset(sep=false); run("device, BL_INTERP_SEP=0", devf)
allset(cs=false); run("device, BL_CONV_SPEC=0", devf)
allset(bd=false); run("device, BL_BASE_DEV=0", devf)
allset(fc=false); run("device, BL_FFTCACHE=0", devf)
allset(n32=false, cc=false, sep=false, cs=false, bd=false, fc=false); run("device, ALL toggles off", devf)
