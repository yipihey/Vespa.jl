# P13c task 1a: ladder scan of the P13b search patch (non-periodic).  The finder smooths the STORED tidal tensor T_ij (which includes the DeepDisp outside tide) with the
# spherical top-hat (StreamFFT Mult(:id; win = R) per component, 6 forward transforms per radius batch), instead of the tide of the patch-periodic delta.
# The 1026x1026x1024 patch is cropped to the 1024^3 interior (x,y: cells 2:1025); the FFT is periodic over the crop, so every candidate within R + margin of a face is
# contaminated by wrap-around; the selection script masks those (distance to every face >= R + 4 cells; the target >= 2 R_max + 16 cells).
#   JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB julia -t 16 --project=lib/ZoomLPT/scripts/p10 scan13c.jl [rmin_cells=3] [rmax_cells=48] [per_decade=30]
using ZoomLPT, CUDA, StreamFFT, HDF5, Printf, Statistics, Dates
const ZL = ZoomLPT; const PP = ZL.PeakPatch
const OUT = "/zpool/nvme/data/tabel_scratch/deepzoom/p13c"; mkpath(OUT)
say(m) = (s = "[" * Dates.format(Dates.now(), "HH:MM:SS") * "] " * m; println(s); flush(stdout); open(joinpath(OUT, "scan13c.log"), "a") do io; println(io, s); end)
rmin = length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 3.0; rmax = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 48.0; pdec = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 30.0
src = "/zpool/nvme/data/tabel_scratch/deepzoom/p13b/search1024/search_patch.h5"
N = 1024; dx = 2.0^-9; L = N * dx
t0 = time()
T6 = Vector{Array{Float32,3}}()
h5open(src, "r") do f
    for nm in ("T11", "T22", "T33", "T12", "T13", "T23"); push!(T6, Float32.(f[nm][2:1025, 2:1025, 1:1024])); say("loaded $nm  mean $(mean(T6[end]))  rms $(std(T6[end]))"); end
end
say(@sprintf("loaded 6 components (cropped to %d^3) in %.0f s; mean trace %.3f, rms trace %.3f", N, time() - t0, mean(T6[1] .+ T6[2] .+ T6[3]), std(T6[1] .+ T6[2] .+ T6[3])))
include(joinpath(@__DIR__, "..", "p13b", "common13.jl")); include(joinpath(@__DIR__, "..", "p13b", "lin13.jl"))
bg, lt = load_lin13()
# collapse table; ladder; scan with the all-matter growth table of the scale k_eff = 2.5/R_L (threshold zmin only fixes the candidate floor)
a_s = 1 / 201.0; Dm = 0.00633891
function growth_k(k)
    lna = collect(range(log(a_s), 0.0; length = 240))
    lnD = [log(Dm * ZL.lin_T(lt, :m, k, exp(l)) / ZL.lin_T(lt, :m, k, a_s)) for l in lna]
    PP.GrowthTable(lna, lnD)
end
RL = rl_of_mass(1e6); keff = 2.5 / RL
g = growth_k(keff)
say(@sprintf("R_L(1e6 Msun) = %.4f kpc/h = %.2f cells; k_eff = %.1f h/Mpc; Deff(z=15) = %.4f (D_LCDM(15) = %.4f), Deff(z=17.5) = %.4f, Deff(z=0) = %.4f", RL * 1e3, RL / dx, keff, PP.growth_at(g, 15), ZL.lcdm_growth_ratio(15.0; Om = COSMO13.Omega_m), PP.growth_at(g, 17.5), PP.growth_at(g, 0.0)))
tab = PP.default_table(); say("collapse table ready")
radii = PP.ladder(rmin * dx, rmax * dx; per_decade = pdec)
say("ladder: $(length(radii)) radii, $(radii[1]/dx) .. $(radii[end]/dx) cells")
eng = StreamFFT.Engine(Float32; budget = 40 * 2^30, host_budget = 400 * 2^30, path = :A)
ZMIN = 9.0
hthr = 1 / PP.growth_at(g, ZMIN)
nR = length(radii)
Qs = [PP._Qof(R, N, L, 2.5, 16) for R in radii]
scan = PP.PatchScan(Float64(L), N, radii, zeros(nR), Qs, Int[], NTuple{3,Float64}[], Float32[], NTuple{6,Float32}[], hthr, Dict{String,Float64}("t_fft" => 0.0, "t_scan" => 0.0, "n_forward" => 0.0))
h0 = L / N; order = sortperm(radii; rev = true); nbatch = 3; b = 1
mean_tr = zeros(nR)
while b <= nR
    Q = Qs[order[b]]; e = b
    while e < nR && e - b + 1 < nbatch && Qs[order[e+1]] == Q; e += 1; end
    ids = order[b:e]; global b = e + 1
    Ts = [ntuple(_ -> Array{Float32}(undef, Q, Q, Q), 6) for _ in ids]
    ta = time()
    for c in 1:6
        outs = [StreamFFT.Out(Ts[m][c]; mult = StreamFFT.Mult(:id; win = radii[r]), Q = (Q, Q, Q)) for (m, r) in enumerate(ids)]
        StreamFFT.spectral_apply!(eng, T6[c], outs; P = (N, N, N), h = h0)
    end
    scan.stats["t_fft"] += time() - ta; scan.stats["n_forward"] += 6
    for (m, r) in enumerate(ids)
        t1 = time()
        s2, idx, hv, Tc = PP.collapse_scan_gpu(Ts[m], tab, hthr)
        scan.stats["t_scan"] += time() - t1
        scan.sigma[r] = sqrt(s2 / Q^3); mean_tr[r] = mean(Ts[m][1] .+ Ts[m][2] .+ Ts[m][3])
        st = N ÷ Q
        for (n1, ix) in enumerate(idx)
            i0 = (ix - 1) % Q; j0 = ((ix - 1) ÷ Q) % Q; k0 = (ix - 1) ÷ (Q * Q)
            push!(scan.kidx, r); push!(scan.pos, (((i0 * st) + 0.5) * h0, ((j0 * st) + 0.5) * h0, ((k0 * st) + 0.5) * h0))
            push!(scan.h, hv[n1]); push!(scan.T, ntuple(c -> Tc[c, n1], 6))
        end
        say(@sprintf("  R = %.4f kpc/h (%.1f cells)  Q = %d  rms delta_R (patch) = %.4g  mean = %.3f  candidates %d", radii[r] * 1e3, radii[r] / dx, Q, scan.sigma[r], mean_tr[r], length(idx)))
    end
end
say(@sprintf("scan done: %.0f s total (fft %.0f s, kernels %.0f s), %d candidates; GPU peak used %.1f GiB", time() - t0, scan.stats["t_fft"], scan.stats["t_scan"], length(scan.h), (CUDA.total_memory() - CUDA.available_memory()) / 2^30))
h5open(joinpath(OUT, "scan13c.h5"), "w") do f
    f["radii"] = scan.radii; f["sigma_patch"] = scan.sigma; f["mean_tr"] = mean_tr; f["Qs"] = scan.Qs; f["kidx"] = scan.kidx
    f["pos"] = reduce(hcat, [collect(p) for p in scan.pos]); f["h"] = scan.h; f["T"] = reduce(hcat, [collect(t) for t in scan.T])
    a = HDF5.attributes(f); a["L"] = L; a["N"] = N; a["dx"] = dx; a["hthr"] = hthr; a["zmin"] = ZMIN; a["keff"] = keff; a["crop"] = "x,y cells 2:1025, z 1:1024 of the 1026x1026x1024 search patch"
end
say("wrote scan13c.h5")
