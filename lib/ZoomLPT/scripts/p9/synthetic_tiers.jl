# P9b step 4 (GPU): tier-following refinement in the microhalo-like geometry (every tier shell 30 own-cells wide, tile = 8 cells): synthetic nested lattice (psi = 0), tiers 0..J-1 with
# R_f = 60 fine cells, doubling radii, h_top = d_(J-2) so that the outermost tier (block 2 h_top) is SOFTENED by the cube-averaged force.  Checks `tier_refine_violations`, the live blocks,
# and times a few global KDK steps at ~4 M particles.   (no table physics: shell/ext/hole off)
#   julia -t 8 --project=<snap>/lib/ZoomLPT/scripts/p3_blockamr lib/ZoomLPT/scripts/p9/synthetic_tiers.jl [J=5] [nsteps=10]
using BlockAMR, ZoomLPT, CUDA, HDF5, Printf, LinearAlgebra, Statistics
const BA = BlockAMR; const ZL = ZoomLPT
include(joinpath(@__DIR__, "common9.jl"))
J = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 5; nstep = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 10; jtop = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 3   # h_top = d_jtop
be = BA.backend(:cuda); tab = ZL.read_table(TABLE)
d0 = 1 / 256; Rf = 60d0; rout = [Rf * 2.0^j for j in 0:J-1]; htop = d0 * 2.0^jtop
NB = 16 * cld(ceil(Int, 2.4 * rout[end] / htop), 16); L = NB * htop
x = Float64[]; tiers = Int8[]; blk = Float64[]
for j in 0:J-1
    d = d0 * 2.0^j; rin = j == 0 ? 0.0 : rout[j]; n = ceil(Int, rout[j+1] / d) + 1
    for k in -n:n-1, jj in -n:n-1, i in -n:n-1
        c = ((i + 0.5) * d, (jj + 0.5) * d, (k + 0.5) * d); r = sqrt(c[1]^2 + c[2]^2 + c[3]^2)
        (r >= rin && r < rout[j+1]) || continue
        push!(x, c[1], c[2], c[3]); push!(tiers, j); push!(blk, d)
    end
end
x = reshape(x, 3, :); n = size(x, 2); V = blk .^ 3
@printf("synthetic tiers J=%d: particles per tier %s (total %d), h_top = %.5f = %.0f d0, NB = %d, L = %.3f\n", J, string([count(==(j), tiers) for j in 0:J-1]), n, htop, htop / d0, NB, L)
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm = OMEGA_M)
d_tier = [d0 * 2.0^j for j in 0:J-1]; lj = [max(0, ceil(Int, log2(htop / d) - 1e-9)) for d in d_tier]; lstat = maximum(lj)
hier = AMRHierarchy(; nbase = (NB, NB, NB), B = 16, backend = :cuda, T = Float16, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = max(lstat, 1), scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB); ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
pol = BlockRefinementPolicy(; dthresh = 3.0, nbuf = 2, every = 4, lmax = lstat, dm_criterion = true, must_refine_lmax = lstat, must_refine_thr = 0.5)
a = step_list()
hz = HybridZoom(hier, spec, it; x_rel = x, p_rel = zeros(3, n), V, a0 = a[1], mode = :frame, gradient = :native, amr_levels = lstat, policy = pol, regrid_every = 4, mg = (ncycle = 12, mgeps = 1e-5))
hz.use_ext = false; hz.use_hole = false; hz.use_shell = false
BA.set_tiers!(hz, tiers; block = blk, drive = tiers .== 0)
BA.set_tier_refinement!(hz, d_tier; r_out = (get(ENV, "P9_TRIM", "1") == "1" ? rout : nothing))
for _ in 1:lstat+1; BA.tier_regrid!(hz); end
tr = BA.get_tiers(hz)
live = [length(hier.levels[l+1].live) for l in 0:lstat]
v = BA.tier_refine_violations(hz)
@printf("lj = %s, softened particles %d (ns per tier %s), live blocks per level %s\n", string(lj), tr.nsoft, string(tr.ns_of_tier), string(live))
@printf("tier-j particles in tiles finer than l_j: count %s, fraction %s\n  by tier x level (levels 1..%d):\n%s\n", string(v.count), string(round.(v.frac, digits = 4)), lstat, string(v.by_tier))
CUDA.@sync BA.hybrid_compute_accel!(hz, a[1])
t0 = time(); BA.hybrid_run!(hz, a[2:nstep+1]); CUDA.synchronize(); tel = time() - t0
@printf("%d global KDK steps: %.2f s = %.3f s/step for %d particles (%.1f ns/particle-step), GPU mem %.2f GiB\n", nstep, tel, tel / nstep, n, 1e9 * tel / nstep / n, (CUDA.total_memory() - CUDA.free_memory()) / 2^30)
v2 = BA.tier_refine_violations(hz); @printf("after the steps: violation fractions %s\n", string(round.(v2.frac, digits = 4)))
ct = BA.tier_contamination(hz, [10d0, 30d0, Rf]); @printf("coarse content within [10, 30, 60] d0: n_coarse %s of %s\n", string(ct.n_coarse), string(ct.n_total))
