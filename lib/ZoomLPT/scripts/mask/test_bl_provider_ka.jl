# R7: the PRODUCTION provider path (deepdisp_provider_ka + export hook + bl_provider with ld.sel) vs the plain dense KA provider on the same real hierarchy and cell selections,
# on the GPU.  Isolates export/capture, base build, cell mapping, Float32, frame V and psi2 from the block recursion itself.
# usage: julia -t 8 --project=../p10 test_bl_provider_ka.jl <meta dir> <l_base> [nsel=300000] [filtered=0|1] [order=2]
using Panphasia, ZoomLPT, KernelAbstractions, FFTW, Printf, Statistics, Random
const USECU = get(ENV, "BACKEND", "cuda") == "cuda"; USECU && (using CUDA)
BE() = USECU ? CUDABackend() : KernelAbstractions.CPU()
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const P = Panphasia; const DD = ZoomLPT.DeepDisp; const ZL = ZoomLPT; Random.seed!(11); FFTW.set_num_threads(4)
dn = ARGS[1]; lb = parse(Int, ARGS[2]); nsel = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 300000; filtd = length(ARGS) >= 4 && ARGS[4] == "1"; order = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 2
DIN = parse(Float64, get(ENV, "DIN", "0.00633891"))      # production growth ratio: providers are fed delta/D (D = 1 reproduces the old test)
L = 16384.0; pm = P.music_meta(dn); e = P.Engine(KernelAbstractions.CPU())
noise(l, np) = (g = P.level_geom(pm, l); Tuple(g.n) == Tuple(np) || error("geom $l"); P.level_noise(e, g))
r = ZL.music_conv_fields(dn; backend=KernelAbstractions.CPU(), T=Float64, wait=false, noise, tabs=[DD.read_tf_table(joinpath(dn, "tf1.bin"))], shift=(0, 0, 0)); m = r.fields[1]
lastl = m.levels[end]; dxL = L / 2.0^lastl.level; stL = ZL.music_true_start(m, lastl.level); q_ref = [(stL[a] + lastl.n[a] / 2 + 0.5) * dxL for a in 1:3]
lays = [(l.level, Int64.(ZL.music_true_start(m, l.level)), l.n) for l in m.levels]
filt = nothing
if filtd
    include(joinpath(@__DIR__, "..", "p13b", "lin13.jl")); SPm = ZL.Species; bgl, ltl = load_lin13(); a0 = 0.004975124378109453
    rcv = k -> SPm.class_ratio(ltl, :Gc, :dc, min(k, 2.6e4), a0); rinfv = rcv(2.6e4); LKS = collect(range(log(1e-3), log(2.6e4); length=3000)); VAL = [rcv(exp(x)) / rinfv for x in LKS]
    filt = k -> (u = (log(clamp(k, 1e-3, 2.6e4)) - LKS[1]) / (LKS[2] - LKS[1]); i = clamp(floor(Int, u) + 1, 1, length(LKS) - 1); f = u - (i - 1); (1 - f) * VAL[i] + f * VAL[i+1])
end
Sf = filtd ? 64 : 48; o = filtd ? 1 : order
w = DD.KAWork(BE(), Float32)
if USECU
BL.BL_RECLAIM[] = () -> (GC.gc(); CUDA.reclaim())      # the same memory hooks as prepare17's mkprov_bl
BL.BL_FREEMEM[] = () -> (hard = CUDA.memory_limits()[2]; fr = Int(CUDA.available_memory()) + Int(CUDA.cached_memory()); hard == 0 ? fr : min(fr, Int(hard) - Int(CUDA.used_memory())))
BL.BL_FREEMEM_HOOK[] = BL.BL_FREEMEM[]
BL.BL_MEMLOG[] = tag -> println("[BL mem] ", tag, ": free ", round(CUDA.available_memory() / 2^30; digits=2), " GiB, pool used ", round(CUDA.used_memory() / 2^30; digits=2), " GiB")
BL.BL_MEMLOG_HOOK[] = BL.BL_MEMLOG[]
end
ctx = BL.bl_context(dn; l_base=lb, filt=filt, order=o, S=Sf, hH=32, H2=24, B=64, dev_w=w, dev_engine=P.Engine(BE()))
using Serialization
sfx = filtd ? "_vel" : ""; ddir = get(ENV, "DENSE_DIR", "/zpool/nvme/data/tabel_scratch/icspeed/ddchain25ka")      # the dense KA chain files (dd_chain_ka.jl): reference psi/psi2 + V per level
pexp = DD.deepdisp_provider_ka(lays; order=o, filter=filt, backend=BE(), T=Float32, work=w, export_level=lb, export_cb=BL.bl_capture_ka(ctx))
pbl = BL.bl_provider(pexp, ctx)
rms(x) = sqrt(mean(abs2, x)); rel(a, b) = rms((a .- mean(a; dims=2)) .- (b .- mean(b; dims=2))) / rms(b .- mean(b; dims=2))
function bands(Pa, Pb, n, dx)      # Pa, Pb: 3 arrays (n,n,n) in (x,y,z) memory order (x fastest) -> (HP rms a, HP rms b, [(P_b/P_a, r) per band])
    han = [sin(π * (i - 0.5) / n)^2 for i in 1:n]; W = han .* reshape(han, 1, :) .* reshape(han, 1, 1, :); mm = [i <= n ÷ 2 ? i : i - n for i in 0:n-1]; k1 = 2π .* mm ./ (n * dx); kN = π / dx
    kk = [sqrt(k1[i]^2 + k1[j]^2 + k1[k]^2) for i in 1:n, j in 1:n, k in 1:n]; mr(x) = x .- mean(x)
    hp(f) = sqrt(sum((F = fft(mr(x) .* W); F[kk .< kN / 8] .= 0; sum(abs2, ifft(F)) / length(F)) for x in f))
    dv(f) = (F = [fft(mr(x) .* W) for x in f]; [im * (k1[i] * F[1][i, j, k] + k1[j] * F[2][i, j, k] + k1[k] * F[3][i, j, k]) for i in 1:n, j in 1:n, k in 1:n])
    Da = dv(Pa); Db = dv(Pb); out = Tuple{Float64,Float64}[]
    for (lo_, hi_) in ((kN / 16, kN / 8), (kN / 8, kN / 4), (kN / 4, kN / 2)); m = (kk .>= lo_) .& (kk .< hi_); pa = sum(abs2, Da[m]); pb = sum(abs2, Db[m]); pc = real(sum(Da[m] .* conj.(Db[m]))); push!(out, (pb / pa, pc / sqrt(pa * pb))); end
    (hp(Pa), hp(Pb), out)
end
for (il, lev) in enumerate(m.levels)
    l = lev.level; dx = L / 2.0^l; hw = 32; nn_ = lev.n; c0 = (nn_[1] ÷ 2, nn_[2] ÷ 2, nn_[3] ÷ 2)
    sel = l > lb ? vec([(c0[1] - hw + i) + nn_[1] * ((c0[2] - hw + j - 1) + nn_[2] * (c0[3] - hw + k - 1)) for i in 1:2hw, j in 1:2hw, k in 1:2hw]) : nothing        # a 64^3 cube at the patch centre, x fastest
    ld = (; level=l, dx, n=lev.n, start=Int64.(ZL.music_true_start(m, l)), shift=m.shift, boxlength=L, delta=ZL.music_delta(lev, DIN), q_ref, D=DIN, order=o, first=il == 1, sel)
    rb = pbl(ld)
    if l > lb
        dd = deserialize(joinpath(ddir, @sprintf("L%02d%s.jls", l, sfx))); selg(A, V) = permutedims((reshape(Float64.(A), :, 3) .+ reshape(Float64.(V), 1, 3))[sel, :])
        s1 = selg(dd.psi, dd.V) ./ DIN; s2 = rb[1] .+ rb[3]; n = 2hw
        ps2 = (rb[2] === nothing || dd.psi2 === nothing) ? "n/a" : @sprintf("%.3e", rel(Float64.(rb[2]) .+ rb[4], selg(dd.psi2, dd.V2) ./ DIN^2))
        s12 = (rb[2] === nothing || dd.psi2 === nothing) ? nothing : (selg(dd.psi2, dd.V2) ./ DIN^2, Float64.(rb[2]) .+ rb[4])
        cube(S) = [reshape(S[c, :], n, n, n) for c in 1:3]; (hpa, hpb, bd) = bands(cube(s1), cube(s2), n, dx)
        @printf("L%d (%s): production flow vs dense chain files, 64^3 cube: psi1 rel %.3e, psi2 rel %s, V diff %.2e | HP(k>kN/8) rms dense %.3e flow %.3e | bands P_flow/P_dense,r: %s\n", l, l == m.levelmax - 1 ? "restricted LEV-1" : "block-local", rel(s2, s1), ps2, maximum(abs.(dd.V ./ DIN .- rb[3])), hpa, hpb, join([@sprintf("%.3f,%.3f", a, b) for (a, b) in bd], "  "))
        if s12 !== nothing; (h2a, h2b, bd2) = bands(cube(s12[1]), cube(s12[2]), n, dx); @printf("      psi2 (dense carries 1/D^2): HP(k>kN/8) rms dense %.3e flow %.3e (ratio %.3f) | bands P_flow/P_dense,r: %s\n", h2a, h2b, h2b / h2a, join([@sprintf("%.3f,%.3f", a, b) for (a, b) in bd2], "  ")); end
    end
end
