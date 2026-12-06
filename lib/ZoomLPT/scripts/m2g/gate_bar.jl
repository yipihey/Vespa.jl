# Part A gate (step 2 after the MUSIC2 GPU port): MUSIC's own baryon branch (main.cc:928-1350, baryons = yes, 2LPT, LLA) on the GPU vs the instrumented MUSIC dump.
#   flock gpu.lock numactl --cpunodebind=6 --preferred=6 julia -t 8 --project=lib/ZoomLPT/scripts/p10 gate_bar.jl <ref dump dir (baryon run)> <noise dir (meta.txt, noise_LXX.bin)> [passes=cv,bv,cd,bd]
# Passes (dump tag prefix): cv_ CDM velocities (theta_cdm kernel, 2LPT 6/7, vfact), bv_ baryon velocities (theta_baryon), cd_ CDM displacements (delta_cdm, 3/7),
# bd_ baryon density (delta_baryon; f and the LLA density 1/det(I + D2 u1d) - 1 of u1d = u1 + 3/7 u2, normalize_density).
# The convolution kernel of each pass is MUSIC's own tf table kern_<tf_type>.bin (dumped by the instrumented MUSIC), the white noise MUSIC's noise_LXX.bin.
using Printf, Statistics, KernelAbstractions, CUDA, FFTW
FFTW.set_num_threads(8)
include(joinpath(@__DIR__, "../../src/m2g_ic.jl")); using .M2GIC
include(joinpath(@__DIR__, "../../src/m2g_cosmo.jl")); using .M2GCosmo
import ZoomLPT; const DD = ZoomLPT.DeepDisp
const MG_ = M2GIC.M2GMG; const NB = 4
refdir = ARGS[1]; noisedir = ARGS[2]
passes = length(ARGS) >= 3 ? split(ARGS[3], ",") : ["cv", "bv", "cd", "bd"]
be = CUDABackend()
function read_geo(refdir, tag)
    geo = Dict{Int,MG_.Geo}()
    for l in eachline(joinpath(refdir, "log.txt"))
        p = split(l)
        length(p) >= 13 && p[1] == "D" && p[2] == tag && (geo[parse(Int, p[3])] = MG_.Geo((parse(Int, p[4]), parse(Int, p[5]), parse(Int, p[6])), (parse(Int, p[8]), parse(Int, p[9]), parse(Int, p[10]))))
    end
    return geo
end
function readref(tag, l, g; gh=false)
    n = g.n; d = gh ? (n[3] + 2NB, n[2] + 2NB, n[1] + 2NB) : (n[3], n[2], n[1])
    A = Array{Float64,3}(undef, d...); open(io -> read!(io, A), joinpath(refdir, @sprintf("%s_L%02d.f64", tag, l))); A
end
inter(a, g) = Float64.(Array(a)[NB+1:NB+g.n[3], NB+1:NB+g.n[2], NB+1:NB+g.n[1]])
relrms(a, b) = sqrt(sum(abs2, a .- b) / length(a)) / sqrt(sum(abs2, b) / length(b))
spin = be -> (s = CUDA.stream(); while !CUDA.isdone(s); end)
ZR = get(ENV, "M2G_ZR", "0") == "1"     # ZeroRadiation = no (radiation on) is the default since 6 Dec; M2G_ZR=1 for the old reference
cosmo = MusicCosmo(Omega_m=0.3099, Omega_L=0.6901, H0=67.742, Omega_r=omega_r_music(h=0.67742, Tcmb=2.7255, N_ur=2.046, zero_radiation=ZR)); vfact, _ = vfact_music(cosmo, 200.0)
@printf("vfact %.17g (Omega_r %.10e)\n", vfact, cosmo.Omega_r)
for l in eachline(joinpath(refdir, "log.txt")); startswith(l, "# cosmo") && (mv = parse(Float64, split(l)[4]); @printf("MUSIC vfact %.17g  port/MUSIC - 1 = %.3e\n", mv, vfact / mv - 1)); end
PASS = Dict("cv" => ("cv_", 4, :vel), "bv" => ("bv_", 5, :vel), "cd" => ("cd_", 1, :disp), "bd" => ("bd_", 2, :lla))
worst = Dict{String,Float64}()
upd(k, r) = (worst[k] = max(get(worst, k, 0.0), r))
rows = String[]
for pn in passes
    pfx, ttype, mode = PASS[pn]
    println("=== pass $pn ($pfx, tf_type $ttype, mode $mode)")
    tab = DD.read_tf_table(joinpath(refdir, "kern_$(ttype).bin"))
    geo = read_geo(refdir, pfx * "f"); lmin, lmax = minimum(keys(geo)), maximum(keys(geo)); Ls = lmin:lmax
    t0 = time()
    r = DD.music_conv(noisedir; backend=be, T=Float32, tabs=[tab], wait=false, dc_fix=false)
    meta = r.meta; fh = DD.music_conv_finish(meta, r.data[1]); r = nothing
    @printf("  conv+finish %.1f s\n", time() - t0)
    for L in Ls
        size(fh[L]) == (geo[L].n[3], geo[L].n[2], geo[L].n[1]) || error("f size L$L")
        rr = relrms(fh[L], readref(pfx * "f", L, geo[L])); upd("$pn f", rr)
    end
    mg = MG_.make_mg(be, Float64, lmin, lmax, geo)
    hy = M2GIC.make_hybrid(be, get(ENV, "M2G_HYBT", "32") == "64" ? Float64 : Float32, maximum(geo[lmax].n))
    out = [Dict(L => KernelAbstractions.zeros(be, Float32, size(mg.u[L+1])...) for L in Ls) for c in 1:3]
    FREF = get(ENV, "M2G_FREF", "0") == "1"       # diagnostic: feed MUSIC's own f (dump) to the MG pipeline instead of the port's convolution
    for L in Ls; MG_.set_f!(mg, L, FREF ? readref(pfx * "f", L, geo[L]) : Float64.(fh[L])); end
    CUDA.synchronize(); t1 = time(); keep = Dict()
    n = M2GIC.run_pass!(mg, geo, hy, mode, out; vfact, keep, solve_kw=(; syncf=spin))
    tt = time() - t1
    @printf("  pass wall %.2f s  cycles %s\n", tt, string(n))
    for (nm, t) in M2GIC.stage_table; @printf("     %-22s %8.3f s\n", nm, t); end
    if mode == :lla
        for L in Ls
            upd("$pn u1d", relrms(inter(keep[:u1c][L], geo[L]), readref(pfx * "u1d", L, geo[L])))
            upd("$pn lla", relrms(inter(out[1][L], geo[L]), readref(pfx * "lla_n", L, geo[L])))
            push!(rows, @sprintf("%s L%02d lla %.2e", pn, L, relrms(inter(out[1][L], geo[L]), readref(pfx * "lla_n", L, geo[L]))))
        end
    else
        for L in Ls
            upd("$pn u1", relrms(inter(keep[:u1c][L], geo[L]), readref(pfx * (mode == :vel ? "u1v" : "u1d"), L, geo[L])))
            upd("$pn src2", relrms(inter(keep[:f2][L], geo[L]), readref(pfx * "src2", L, geo[L])))
            upd("$pn u2", relrms(inter(keep[:u2][L], geo[L]), readref(pfx * "u2", L, geo[L])))
        end
        for c in 1:3, L in Ls
            rr = relrms(inter(out[c][L], geo[L]), readref(pfx * (mode == :vel ? "v_" : "x_") * string(c - 1), L, geo[L]))
            upd("$pn " * (mode == :vel ? "v" : "x"), rr); push!(rows, @sprintf("%s c%d L%02d %s %.2e", pn, c - 1, L, mode == :vel ? "v" : "x", rr))
        end
    end
    mg = nothing; hy = nothing; out = nothing; keep = nothing; GC.gc(); CUDA.reclaim()
end
println(join(rows, "\n"))
for (k, v) in sort(collect(worst)); @printf("GATE %-12s worst %.2e (<=1e-5) %s\n", k, v, v <= 1e-5 ? "PASS" : "FAIL"); end
println("===== DONE =====")
