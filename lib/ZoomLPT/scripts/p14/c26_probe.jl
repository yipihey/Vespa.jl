# P13c layout step: S6 (tier-in-too-fine-tile fraction at a_start) for candidate tier counts, on a SYNTHETIC lattice (psi = 0) with the real layout geometry (tier radii, spacings, h_top, NB,
# B = 8, nbuf 2, marg_fac 3 = the run's settings).  No table physics (ext/hole/shell off).  Used only to choose J; the final S6 is measured on the real ICs.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB julia -t 8 --project=lib/ZoomLPT/scripts/p10 s6_layout.jl <J> [R_T_RL=28]
using BlockAMR, ZoomLPT, CUDA, HDF5, TOML, Printf, LinearAlgebra, Statistics
const BA = BlockAMR; const ZL = ZoomLPT
include(joinpath(@__DIR__, "..", "p13b", "common13.jl"))
OUT = "/zpool/nvme/data/tabel_scratch/deepzoom/p13c"; tg = TOML.parsefile(joinpath(OUT, "target13c.toml")); inf = TOML.parsefile(joinpath(OUT, "infall13c.toml"))
J = parse(Int, ARGS[1]); LEV = parse(Int, ARGS[2]); RTrl = 27.6; RFKPC = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 45.44510674286004; NSTEP = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 3
RL = tg["R_L_of_M_hMpc"]; Rf = RFKPC * 1e-3; RT = RTrl * RL; L0 = BOX13
lay = ZL.many_level_layout(; R_f = Rf, R_T = RT, dx_f = L0 / 2.0^LEV, L = L0, R_L = RL, levelmin = 9, w_factor = 0.64, n_tiers = J)
be = BA.backend(:cuda); tab = ZL.read_table("/zpool/nvme/data/tabel_scratch/deepzoom/p14/prep/table.h5")
d0 = lay.dx_f; NB = lay.NB; L = lay.L_dom; htop = lay.h_top; rout = [t.r_out for t in lay.tiers]
x = Float64[]; tiers = Int8[]; blk = Float64[]
for t in lay.tiers
    d = t.d; n = ceil(Int, t.r_out / d) + 1; sizehint!(x, length(x) + 3 * round(Int, 1.1 * t.n_part)); sizehint!(tiers, length(tiers) + round(Int, 1.1 * t.n_part)); sizehint!(blk, length(blk) + round(Int, 1.1 * t.n_part))
    for k in -n:n-1, jj in -n:n-1, i in -n:n-1
        c = ((i + 0.5) * d, (jj + 0.5) * d, (k + 0.5) * d); r2 = c[1]^2 + c[2]^2 + c[3]^2
        (r2 >= t.r_in^2 && r2 < t.r_out^2) || continue
        push!(x, c[1], c[2], c[3]); push!(tiers, t.j); push!(blk, d)
    end
end
x = reshape(x, 3, :); n = size(x, 2); V = blk .^ 3
@printf("J=%d: particles per tier %s (total %d), h_top = %.3f kpc/h = %.0f d0, NB = %d, L_dom = %.3f\n", J, string([count(==(j), tiers) for j in 0:J-1]), n, htop * 1e3, htop / d0, NB, L)
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm = 0.3099)
d_tier = [t.d for t in lay.tiers]; lj = [max(0, ceil(Int, log2(htop / d) - 1e-9)) for d in d_tier]; lstat = maximum(lj)
hier = AMRHierarchy(; nbase = (NB, NB, NB), ng = 3, B = 8, backend = :cuda, T = Float32, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = max(lstat, 1), scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB); ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
pol = BlockRefinementPolicy(; dthresh = 8.0 / 8.0^lstat, nbuf = 2, every = 4, lmax = lstat, dm_criterion = true, must_refine_lmax = lstat, must_refine_thr = 0.5)
hz = HybridZoom(hier, spec, it; x_rel = x, p_rel = zeros(3, n), V, a0 = 1 / 201.0, mode = :frame, gradient = :fd4amr, amr_levels = lstat, policy = pol, regrid_every = 4, mg = (ncycle = 12, mgeps = 1e-5),
                fine_idx = BA.to_device(be, Int32.(findall(==(0), tiers)), Int32), compensated = true)
hz.use_ext = false; hz.use_hole = false; hz.use_shell = false; CUDA.reclaim()
BA.set_tiers!(hz, tiers; block = blk, drive = tiers .== 0)
BA.set_tier_refinement!(hz, d_tier; rtier = tiers, r_out = rout, nbuf = 2, marg_fac = 3.0)
for _ in 1:lstat+1; BA.tier_regrid!(hz); end
live = [length(hier.levels[l+1].live) for l in 0:lstat]
v = BA.tier_refine_violations(hz)
@printf("static levels %d, l_j = %s, live blocks per level %s\nS6: tier-j particles in tiles finer than l_j: count %s fraction %s (max %.4f; gate 0.02)\n", lstat, string(lj), string(live), string(v.count), string(round.(v.frac, digits = 4)), maximum(v.frac))
ef = BA.ext_footprint_check(hz); @printf("Phi_ext footprint: R_union %.3e / R_valid %.3e (ratio %.3f)\nGPU mem %.2f GiB\n", ef.R_union, ef.R_valid, ef.ratio, (CUDA.total_memory() - CUDA.free_memory()) / 2^30)

mem() = (GC.gc(); CUDA.reclaim(); (CUDA.total_memory() - CUDA.free_memory()) / 2^30)
@printf("after setup: GPU mem %.2f GiB, %d particles\n", mem(), n)
if NSTEP > 0
    ts = Float64[]; a_ = Ref(1 / 201.0)
    for i in 1:NSTEP; an = a_[] * exp(0.02); t = @elapsed (BA.hybrid_step!(hz, an); CUDA.synchronize()); push!(ts, t); a_[] = an; end
    @printf("hybrid steps (psi = 0 lattice at rest, no table terms): %s s ; GPU mem %.2f GiB\n", string(round.(ts, digits = 2)), mem())
end
