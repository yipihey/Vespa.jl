# P10 step 4: outside table for a target on the GPU generator with the shapes from StreamFFT (the 1024^3 device nLPT does not fit; ics_stream.jl:psi_stream, k_c = 0.4 k_Nyq super-Gaussian n = 6
# applied to delta before the LPT as in T4).  LPT order 2 (psi_3 would need a 3LPT on 1024^3, not available): see the report.
#   R_N = R_T = r_tau(0.4, z_end) (rtau.csv), R_S = 1.64 R_T, taper t = 4 h_top (h_top = 4 cells, the outermost tier spacing).
# usage: JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB julia -t 16 --project=lib/ZoomLPT/scripts/p10 tables10.jl TARGET ZEND [h_top_cells=4] [tag]
using CUDA, ZoomLPT, StreamFFT, FFTW, HDF5, Printf, Statistics, DelimitedFiles, Dates
const ZL = ZoomLPT
include(joinpath(@__DIR__, "common10.jl")); include(joinpath(@__DIR__, "ics_stream.jl"))
FFTW.set_num_threads(1)
name = ARGS[1]; zend = parse(Float64, ARGS[2]); htop = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 4.0
tag = length(ARGS) >= 4 ? ARGS[4] : ""
ORD = parse(Int, get(ENV, "P10_ORDER", "2"))
d, hd = readdlm(joinpath(WL, "rtau.csv"), ','; header = true); ci(nm) = findfirst(==(nm), vec(hd))
row = first(i for i in axes(d, 1) if String(d[i, ci("target")]) == name && Float64(d[i, ci("z_end")]) == zend && Float64(d[i, ci("tau")]) == 0.4)
RN = parse(Float64, get(ENV, "P10_RT_CELLS", string(Float64(d[row, ci("r_tau_cells")])))) * H_MESH
tdir = joinpath(WL, "tables"); mkpath(tdir)
path = joinpath(tdir, @sprintf("%s_z%.0f_h%g%s.h5", name, zend, htop, tag)); isfile(path) && (say("exists $path"); exit(0))
qc = h5open(f -> read(f["$name/q_c"]), joinpath(WL, "targets.h5"), "r")
KNYQ = π * NP / L_BOX; kc = 0.4 * KNYQ; nfilt = 6.0
t_load = @elapsed δ32 = h5open(f -> Float32.(read(f["delta"])), joinpath(WL, "delta_P10_N1024.h5"), "r")
eng = StreamFFT.Engine(Float32)
t_psi = @elapsed psi1, psi2 = psi_stream(eng, δ32, L_BOX; filter = k -> exp(-(k / kc)^nfilt))
δ32 = nothing; GC.gc()
say(@sprintf("filtered psi1, psi2 via StreamFFT (%s): %.0f s", StreamFFT.last_path(eng), t_psi))
c2 = 3 / 7
n = NP^3
Pdev = [CUDA.zeros(Float32, n, 3) for _ in 1:2]
for c in 1:3
    copyto!(Pdev[1], (c - 1) * n + 1, vec(psi1[c]), 1, n)
    tmp = CuArray(vec(psi2[c])); tmp .*= Float32(c2); copyto!(Pdev[2], (c - 1) * n + 1, tmp, 1, n); CUDA.unsafe_free!(tmp)
end
psi1 = psi2 = nothing; GC.gc(); CUDA.reclaim()
say(@sprintf("shapes on device: %.1f GiB used", (CUDA.total_memory() - CUDA.free_memory()) / 2^30))
δ64 = h5open(f -> read(f["delta"]), joinpath(WL, "delta_P10_N1024.h5"), "r")
f = ZL.linear_field(δ64; L = L_BOX); δ64 = nothing; GC.gc()
D0 = ZL.growth_D(1 / (1 + ZSTART_PM); Ωm = OMEGA_M); D1 = ZL.growth_D(1 / (1 + zend); Ωm = OMEGA_M)
t_ = 4htop * H_MESH
prov = Dict("target" => name, "z_end" => zend, "R_N" => RN, "panphasia_descriptor" => DESCRIPTOR, "shapes" => "StreamFFT psi1, psi2 (c2 = 3/7), k_c = 0.4 k_Nyq n = 6, LPT order 2", "h_top_cells" => htop)
t0 = time()
tab = ZL.generate_table(f; N_t = 16, Drange = (D0, D1), Omega_m = OMEGA_M, device = :gpu, lean = true, q_c = qc, R_N = RN, w = 0.64RN, t = t_, order = ORD, k_c = kc, n = nfilt,
                        l_max = 24, image_mesh = parse(Int, get(ENV, "P10_IMESH", "48")), mesh = (haskey(ENV, "P10_MESH") ? parse(Int, ENV["P10_MESH"]) : :auto), R_out = (haskey(ENV, "P10_ROUT") ? parse(Float64, ENV["P10_ROUT"]) * L_BOX : nothing), t_out = (haskey(ENV, "P10_TOUT") ? parse(Float64, ENV["P10_TOUT"]) * L_BOX : nothing), shapes = Pdev[1:ORD], provenance = prov,
                        cosmology = Dict("sigma_8" => SIGMA8, "n_s" => 0.96822, "H0" => 67.742, "Omega_b" => 0.048891054, "transfer" => "CLASS"))
tt = time() - t0
ZL.write_table(path * ".tmp", tab); ZL.read_table(path * ".tmp"); mv(path * ".tmp", path)
info = ZL.GPU_LAST[]
say(@sprintf("%s: table %.1f s, M=%d nN=%d nS=%d R_N=%.1f cells R_S=%.1f cells, timers: %s", basename(path), tt, info.M, info.nN, info.nS, tab.R_N / H_MESH, tab.R_S / H_MESH,
             join(("$k=$(round(v, digits=2))" for (k, v) in sort(collect(info.timers); by = first)), " ")))
