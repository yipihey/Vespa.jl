# P3 (c): the same hybrid zoom with 3 levels of dynamic AMR refinement on the particle density (demonstration, not a gate).
#   P3_DTHRESH=3.0 P3_LMAX=3 P3_LDM=2   (frame mode, native BlockAMR level gather)
using BlockAMR, ZoomLPT, CUDA, FFTW, HDF5, Printf, Statistics
include(joinpath(@__DIR__, "..", "t6", "common_n.jl"))
include(joinpath(@__DIR__, "hybrid_ics.jl"))
const BA = BlockAMR; const ZL = ZoomLPT
const P3 = "/zpool/nvme/data/tabel_scratch/deepzoom/p3"
ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0     # adaptive top-hat cloud for the heavy (merged) particles; ρ̄ = 1 in our units
mode = Symbol(get(ENV, "P3_MODE", "frame")); NB = 144; lmax = parse(Int, get(ENV, "P3_LMAX", "3")); ldm = parse(Int, get(ENV, "P3_LDM", "2"))
dth = parse(Float64, get(ENV, "P3_DTHRESH", "3.0")); zr = parse(Float64, get(ENV, "P3_ZR", "0.2"))
name = "halo01"; fac = 2.0
tag = "$(name)_$(mode)_L$(lmax)_ldm$(ldm)_dth$(dth)"
be = BA.backend(:cuda)
tab = ZL.read_table(joinpath(TDIR, @sprintf("%s_%s.h5", name, rtname(fac))))
ic = read_hybrid_ics(joinpath(ICDIR, @sprintf("hyb_%s_%s.h5", name, rtname(fac))))
al = step_list(); nst = length(al); L = NB * H_MESH
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm = OMEGA_M)
hier = AMRHierarchy(; nbase = (NB, NB, NB), B = 16, backend = :cuda, T = Float16, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = lmax, scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB)
pol = BlockRefinementPolicy(; dthresh = dth, nbuf = 2, every = 4, lmax = lmax, dm_criterion = true, zoom_center = (0.5, 0.5, 0.5), zoom_r = zr, zoom_lmin = 1)
hz = HybridZoom(hier, spec, it; x = ic.x, p = ic.p, V = ic.V, a0 = al[1], mode, gradient = :native, amr_levels = lmax, ldm, policy = pol, regrid_every = 4,
                mg = (ncycle = 12, mgeps = 1e-5), fine_idx = BA.to_device(be, Int32.(findall(ic.level .== 8)), Int32))
outk = Dict{Int,Int}(); for (j, z) in enumerate(OUT_Z); outk[argmin(abs.(al .- 1 / (1 + z)))] = j; end
pos = zeros(3, size(ic.x, 2), 3); nblk = Vector{Vector{Int}}()
ts = time()
hybrid_compute_accel!(hz, al[1]); CUDA.synchronize()
hybrid_run!(hz, al[2:end]; callback = (z, i) -> begin
    push!(nblk, [length(hier.levels[l+1].live) for l in 0:length(hier.levels)-1])
    haskey(outk, i + 1) && (pos[:, :, outk[i+1]] = hybrid_positions(z))
    i % 25 == 0 && @printf("  step %d/%d z=%.2f  %.1f s  blocks/level %s\n", i, nst - 1, 1 / z.a - 1, time() - ts, string(nblk[end]))
end)
@printf("AMR run %.1f s, GPU mem %.2f GiB, final blocks %s\n", time() - ts, (CUDA.total_memory() - CUDA.free_memory()) / 2^30, string(nblk[end]))
h5open(joinpath(P3, "amr_$tag.h5"), "w") do h
    h["pos"] = pos; h["V"] = ic.V; h["nblk"] = hcat(nblk...)
end
