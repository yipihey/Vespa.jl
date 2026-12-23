# test_regrid.jl — Phase 2 gates: dynamic regridding under a 45°-advected
# density pulse crossing block boundaries and the periodic wrap.
#   * composite conservation holds EXACTLY through every regrid generation
#     (restriction before de-refine + PC prolongation on refine are conservative);
#   * refinement tracks the pulse (the densest cell is always on the fine level);
#   * ≥ 3 create/destroy generations + freelist churn + nesting after every rebuild.
const BA = BlockAMR

for BE in BACKENDS
@testset "dynamic regrid tracks advected pulse [$BE]" begin
    hier = AMRHierarchy(; nbase = (32, 32, 32), B = 16, backend = BE, cap0 = 2)
    init_base_level!(hier)
    pol = BlockRefinementPolicy(; dthresh = 1.05, nbuf = 2, every = 4, lmax = 1)
    # Gaussian pulse ρ = 1 + 0.5·exp(−r²/2σ²) advecting along (1,1,0)/√2·0.5
    σ = 0.05; vx = 0.5; vy = 0.5
    x0 = (0.30, 0.30, 0.50)
    prof(t) = x -> begin
        r2 = sum(d -> (mod(x[d] - (x0[d] + (d == 1 ? vx : d == 2 ? vy : 0.0) * t) + 0.5, 1.0)
                       - 0.5)^2, 1:3)
        (1.0 + 0.5 * exp(-r2 / (2σ^2)), vx, vy, 0.0, 1.0)
    end
    set_ic!(hier, 0, prof(0.0))
    build_level_tables!(hier, 0)
    regrid!(hier, pol)                                # initial refinement over the pulse
    @test !isempty(hier.levels[2].live)
    @test check_nesting(hier)
    # re-init BOTH levels from the analytic profile (fine level gets true IC)
    set_ic!(hier, 0, prof(0.0)); set_ic!(hier, 1, prof(0.0))
    M0, _, _, _, E0 = total_conserved(hier)
    t = 0.0; gens = Set{BA.Origin}(); freed = 0
    prevorgs = Set(hier.levels[2].meta[s].origin for s in hier.levels[2].live)
    for n in 1:120
        dt = compute_dt(hier)
        hierarchy_rk2_step!(hier, dt); t += dt
        if n % pol.every == 0
            Mpre, _, _, _, Epre = total_conserved(hier)
            regrid!(hier, pol)
            @test check_nesting(hier)
            Mpost, _, _, _, Epost = total_conserved(hier)
            # regrid itself is exactly conservative (restrict-then-free + PC prolong)
            @test abs(Mpost - Mpre) / Mpre < 1e-6
            @test abs(Epost - Epre) / abs(Epre) < 1e-6
            orgs = Set(hier.levels[2].meta[s].origin for s in hier.levels[2].live)
            freed += length(setdiff(prevorgs, orgs))
            union!(gens, setdiff(orgs, prevorgs))
            prevorgs = orgs
        end
    end
    M1, _, _, _, E1 = total_conserved(hier)
    @test abs(M1 - M0) / M0 < 3e-5                    # whole run incl. all regrids
    @test abs(E1 - E0) / abs(E0) < 3e-5
    @test length(gens) >= 3                           # ≥3 creation generations
    @test freed >= 3                                  # ...and destructions
    @test !isempty(hier.levels[2].freelist) || freed > 0   # slot recycling exercised
    # the pulse peak must live on the fine level and sit near the advected center
    lev1 = hier.levels[2]; hD = Array(lev1.D)
    dmax = 0.0f0; gbest = (0, 0, 0)
    for s in lev1.live
        m = lev1.meta[s]; base = (Int(s) - 1) * lev1.stride
        for k in 1:lev1.B, j in 1:lev1.B, i in 1:lev1.B
            v = hD[base + ((lev1.ng+k-1)*lev1.nd + (lev1.ng+j-1))*lev1.nd + (lev1.ng+i-1) + 1]
            v > dmax && (dmax = v;
                gbest = (Int(m.origin[1]) + i - 1, Int(m.origin[2]) + j - 1, Int(m.origin[3]) + k - 1))
        end
    end
    @test dmax > 1.2                                  # pulse survived (diffused but present)
    xc = ntuple(d -> mod(x0[d] + (d == 1 ? vx : d == 2 ? vy : 0.0) * t, 1.0), 3)
    dxf = BA.level_dx(hier, 1)
    dist = sqrt(sum(d -> (mod((gbest[d] + 0.5) * dxf - xc[d] + 0.5, 1.0) - 0.5)^2, 1:3))
    @test dist < 4σ                                   # tracked through wrap + boundaries
end

@testset "slot compaction: pure data movement + Morton order [$BE]" begin
    # twin hierarchies through the same advected-pulse regrid churn — the ONLY
    # difference is the Morton compaction pass, so every field must agree
    # bit-exactly per block origin (compaction is data movement, nothing else).
    σ = 0.05; vx = 0.5; vy = 0.5; x0 = (0.30, 0.30, 0.50)
    prof = x -> begin
        r2 = sum(d -> (mod(x[d] - x0[d] + 0.5, 1.0) - 0.5)^2, 1:3)
        (1.0 + 0.5 * exp(-r2 / (2σ^2)), vx, vy, 0.0, 1.0)
    end
    pol = BlockRefinementPolicy(; dthresh = 1.05, nbuf = 2, every = 4, lmax = 1)
    mk() = (h = AMRHierarchy(; nbase = (32, 32, 32), B = 16, backend = BE, cap0 = 2);
            init_base_level!(h); set_ic!(h, 0, prof); build_level_tables!(h, 0); h)
    ha, hb = mk(), mk()
    regrid!(ha, pol; compact = true); regrid!(hb, pol; compact = false)
    for h in (ha, hb)
        set_ic!(h, 0, prof); set_ic!(h, 1, prof)
    end
    dtsame = true
    for n in 1:60
        dt = compute_dt(ha)
        dtsame &= (dt == compute_dt(hb))
        hierarchy_rk2_step!(ha, dt); hierarchy_rk2_step!(hb, dt)
        if n % pol.every == 0
            regrid!(ha, pol; compact = true)
            regrid!(hb, pol; compact = false)
            @test check_nesting(ha)
        end
    end
    @test dtsame
    # compacted invariants: dense Morton-sorted slots, empty freelist
    lev = ha.levels[2]; n1 = length(lev.live)
    @test n1 > 0
    @test lev.live == Int32.(1:n1)
    @test issorted([BA._morton(lev.meta[s], lev.B) for s in lev.live])
    @test isempty(lev.freelist)
    @test !compact_level!(ha, 1)                      # idempotent once compacted
    # bit-exact agreement, keyed by origin, every gas field, both levels
    blockmap(lv, fld) = begin
        h = Array(getfield(lv, fld))
        Dict(lv.meta[s].origin =>
             [h[(Int(s)-1)*lv.stride + ((lv.ng+k-1)*lv.nd + (lv.ng+j-1))*lv.nd + (lv.ng+i-1) + 1]
              for i in 1:lv.B, j in 1:lv.B, k in 1:lv.B]
             for s in lv.live)
    end
    for lidx in 1:2, fld in (:D, :S1, :S2, :S3, :Tau, :Ge)
        ma = blockmap(ha.levels[lidx], fld); mb = blockmap(hb.levels[lidx], fld)
        @test keys(ma) == keys(mb)
        @test all(ma[k] == mb[k] for k in keys(ma))
    end
end
end # for BE

# ── Jeans refinement criterion: flag cells where λ_J < N_J·dx.  In code units
# λ_J² = jeans_coef·(Ge·Esc)/ρ²; with uniform ρ=e=1 and jeans_coef=1 ⇒ λ_J²=1,
# so with dx0=1/32 the flag flips at N_J=32 (refine ⟺ 1 < (N_J/32)²).
for BE in BACKENDS
@testset "Jeans criterion threshold [$BE]" begin
    function setup(ρval, eval_)
        hier = AMRHierarchy(; nbase=(32,32,32), B=16, backend=BE, T=Float16, nsp=0,
                            gamma=5/3, cfl=0.3, Lcap=1, scheme=:ctu)
        lev = init_base_level!(hier); build_level_tables!(hier,0)
        n = lev.cap*lev.stride
        hD=zeros(n); hz=zeros(n); hG=zeros(n)
        for s in lev.live
            m=lev.meta[s]; base=(Int(s)-1)*lev.stride
            for k in 1:16, j in 1:16, i in 1:16
                idx = base + ((lev.ng+k-1)*lev.nd+(lev.ng+j-1))*lev.nd+(lev.ng+i-1)+1
                hD[idx]=ρval; hG[idx]=ρval*eval_; # Tau=Ge (v=0)
            end
        end
        BA.encode_from_host!(lev, hD,hz,hz,hz,copy(hG),hG)
        hier, lev
    end
    hier,lev = setup(1.0,1.0); dx0 = BA.level_dx(hier,0)
    for ncell in (64, 16, 48, 24)
        pol = BlockRefinementPolicy(; dthresh=1e30, lmax=1, jeans_ncells=ncell)
        _, cnt = BA._criterion_flags(hier, 0, pol; jeans_coef=1.0)
        pred = 1.0 < (ncell*dx0)^2
        @test (sum(cnt) == length(lev.live)*16^3) == pred
        @test (sum(cnt) == 0) == !pred
    end
    # off-switch: jeans_ncells=0 with a huge density threshold ⇒ nothing flags
    pol0 = BlockRefinementPolicy(; dthresh=1e30, lmax=1, jeans_ncells=0.0)
    _, cnt0 = BA._criterion_flags(hier, 0, pol0; jeans_coef=1.0)
    @test sum(cnt0) == 0
end
end # for BE

# dm_gas_weight: the gas density enters the total-matter test only with weight `dm_gas_weight` (two-fluid zooms use 0: DM/tier-only hierarchy, gas refines via Jeans)
for BE in BACKENDS
@testset "dm_gas_weight switches the gas out of the DM criterion [$BE]" begin
    hier = AMRHierarchy(; nbase = (16, 16, 16), B = 8, backend = BE, nsp = 0, T = Float32, gamma = 5/3, cfl = 0.3)
    init_base_level!(hier); build_level_tables!(hier, 0)
    set_ic!(hier, 0, x -> (0.9, 0.0, 0.0, 0.0, 1.0))                       # smooth gas of density 0.9
    be = BA.backend(BE); dv(x) = BA.to_device(be, Float32.(x), Float32)
    parts = (px = dv([0.5]), py = dv([0.5]), pz = dv([0.5]), vx = dv([0.0]), vy = dv([0.0]), vz = dv([0.0]))
    for (w, expect_all) in ((1.0, true), (0.0, false))
        pol = BlockRefinementPolicy(; dthresh = 0.5, nbuf = 0, every = 1, lmax = 1, dm_criterion = true, dm_gas_weight = w)
        _, cnt = BA._criterion_flags(hier, 0, pol; parts, mass_code = 1e-6)
        @test (sum(cnt) == length(hier.levels[1].live) * 8^3) == expect_all
        w == 0.0 && @test sum(cnt) == 0
    end
end
end

# ── gas-Jeans refinement confined to a region (set_jeans_region!): the Jeans term acts only in blocks whose centre is inside; density/DM terms untouched
for BE in BACKENDS
@testset "Jeans region confinement [$BE]" begin
    hier = AMRHierarchy(; nbase=(32,32,32), B=16, backend=BE, T=Float16, nsp=0, gamma=5/3, cfl=0.3, Lcap=1, scheme=:ctu)
    lev = init_base_level!(hier); build_level_tables!(hier, 0)
    n = lev.cap*lev.stride; hD=ones(n); hG=ones(n); hz=zeros(n)
    BA.encode_from_host!(lev, hD,hz,hz,hz,copy(hG),hG)
    pol = BlockRefinementPolicy(; dthresh=1e30, lmax=1, jeans_ncells=64.0)        # Jeans-unstable everywhere (see the threshold test)
    nblk(cnt) = count(>(0), cnt[lev.live])
    _, c0 = BA._criterion_flags(hier, 0, pol; jeans_coef=1.0)
    @test nblk(c0) == length(lev.live) == 8
    set_jeans_region!(hier; center=(0.25,0.25,0.25), radius=0.1)                  # only the block centred at (.25,.25,.25) of the 2x2x2 blocks
    _, c1 = BA._criterion_flags(hier, 0, pol; jeans_coef=1.0)
    @test nblk(c1) == 1 && sum(c1) == 16^3
    @test in_jeans_region(hier, 0.3, 0.2, 0.25) && !in_jeans_region(hier, 0.75, 0.75, 0.75)
    # M21 S2b: the block is enabled by its NEAREST point (cells inside the sphere may lie in a block whose centre is outside): radius 0.3 about (.25,.25,.25) reaches the three face neighbours (nearest point 0.25), not the edge ones (0.354)
    set_jeans_region!(hier; center=(0.25,0.25,0.25), radius=0.3)
    _, c1n = BA._criterion_flags(hier, 0, pol; jeans_coef=1.0)
    @test nblk(c1n) == 4
    set_jeans_region!(hier; center=(0.25,0.25,0.25), radius=0.1)
    set_jeans_region!(hier; center=(0.02,0.5,0.5), radius=0.1); @test in_jeans_region(hier, 0.97, 0.5, 0.5) && !in_jeans_region(hier, 0.5, 0.5, 0.5)     # periodic
    set_jeans_region!(hier; center=(0.25,0.25,0.25), radius=0.1)
    clear_jeans_region!(hier)
    _, c2 = BA._criterion_flags(hier, 0, pol; jeans_coef=1.0)
    @test nblk(c2) == 8 && jeans_region(hier) === nothing
    # density term is NOT confined: dthresh below the density flags every block even with a tiny region
    pol_d = BlockRefinementPolicy(; dthresh=0.5, lmax=1, jeans_ncells=64.0)
    set_jeans_region!(hier; center=(0.25,0.25,0.25), radius=0.1)
    _, c3 = BA._criterion_flags(hier, 0, pol_d; jeans_coef=1.0)
    @test nblk(c3) == 8
    clear_jeans_region!(hier)
end
end # for BE

# grow-only regrid (adaptive-regrid trigger): never derefines; margin-scaled policy refines a superset
for BE in BACKENDS
@testset "grow_only regrid never removes blocks, margin policy is a superset [$BE]" begin
    hier = AMRHierarchy(; nbase = (32, 32, 32), B = 16, backend = BE, cap0 = 2)
    init_base_level!(hier)
    pol = BlockRefinementPolicy(; dthresh = 1.05, nbuf = 2, every = 4, lmax = 1)
    prof(c) = x -> begin
        r2 = sum(d -> (mod(x[d] - c[d] + 0.5, 1.0) - 0.5)^2, 1:3)
        (1.0 + 0.5 * exp(-r2 / (2 * 0.05^2)), 0.0, 0.0, 0.0, 1.0)
    end
    set_ic!(hier, 0, prof((0.3, 0.3, 0.5))); build_level_tables!(hier, 0)
    regrid!(hier, pol)
    org1 = Set(hier.levels[2].meta[s].origin for s in hier.levels[2].live)
    set_ic!(hier, 0, prof((0.7, 0.7, 0.5)))                  # the pulse moved away: a full regrid would derefine the old blocks
    regrid!(hier, pol; grow_only = true)
    org2 = Set(hier.levels[2].meta[s].origin for s in hier.levels[2].live)
    @test issubset(org1, org2) && length(org2) > length(org1)
    @test check_nesting(hier)
    regrid!(hier, pol)                                       # a full regrid derefines again
    org3 = Set(hier.levels[2].meta[s].origin for s in hier.levels[2].live)
    @test length(org3) < length(org2)
    pm = BA._scaled_policy(pol, 0.25)
    @test pm.dthresh ≈ pol.dthresh / 1.25 && pm.lmax == pol.lmax && pm.nbuf == pol.nbuf
end
end

# refinement-lag guarantee: a regrid refines level l+1 only from the cells flagged on the mesh it started from, so a block it CREATES can already hold flagged cells (cascade lag).
# `_flag_violations` (the adaptive trigger's check) sees them; repeating the regrid (`_regrid_cascade!`'s loop) closes them within Lcap rounds.  Cells whose child block the zoom-sphere filter drops are
# legitimately unrefinable: the check excludes them explicitly (exact octant mask) instead of chasing them.
for BE in BACKENDS
@testset "regrid cascade lag is detected and closed [$BE]" begin
    hier = AMRHierarchy(; nbase = (32, 32, 32), B = 8, backend = BE, cap0 = 2, Lcap = 3)
    init_base_level!(hier)
    pol = BlockRefinementPolicy(; dthresh = 1.2, nbuf = 2, every = 1, lmax = 3, lfac = 1.0)
    prof = x -> (1.0 + 4.0 * exp(-sum(d -> (x[d] - 0.4)^2, 1:3) / (2 * 0.04^2)), 0.0, 0.0, 0.0, 1.0)
    set_ic!(hier, 0, prof); build_level_tables!(hier, 0)
    regrid!(hier, pol)
    @test BA._flag_violations(hier, pol, pol, (;)) > 0       # level 1 was just born: its dense cells are not refined to level 2 yet
    nr = 1
    while BA._flag_violations(hier, pol, pol, (;)) > 0 && nr < 6
        nb = sum(length(l.live) for l in hier.levels); regrid!(hier, pol); nr += 1
        sum(length(l.live) for l in hier.levels) == nb && break
    end
    @test BA._flag_violations(hier, pol, pol, (;)) == 0
    @test nr <= 3 && check_nesting(hier) && !isempty(hier.levels[end].live)
end
@testset "flagged cells whose child block the zoom sphere drops are excluded, not violations [$BE]" begin
    hier = AMRHierarchy(; nbase = (32, 32, 32), B = 8, backend = BE, cap0 = 2, Lcap = 3)
    init_base_level!(hier)
    # the pulse sits 0.4 from the zoom centre: level 1 (keep radius 0.6) is allowed, level 2 (keep radius 0.6 - 0.325 = 0.275) is not
    pol = BlockRefinementPolicy(; dthresh = 1.2, nbuf = 2, every = 1, lmax = 3, lfac = 1.0, zoom_r = 0.6, zoom_lmin = 1, zoom_center = (0.8, 0.4, 0.4))
    prof = x -> (1.0 + 4.0 * exp(-sum(d -> (x[d] - 0.4)^2, 1:3) / (2 * 0.04^2)), 0.0, 0.0, 0.0, 1.0)
    set_ic!(hier, 0, prof); build_level_tables!(hier, 0)
    for _ in 1:4; regrid!(hier, pol); end                      # settled: the regrid cannot refine the remaining flagged cells
    polnz = BlockRefinementPolicy(; dthresh = 1.2, nbuf = 2, every = 1, lmax = 3, lfac = 1.0)      # same criteria, zoom filter off
    @test !isempty(hier.levels[2].live)
    @test BA._flag_violations(hier, polnz, pol, (;)) > 0       # without the exact octant mask the criterion flags (uncovered) leaf cells whose child block is dropped ...
    @test BA._flag_violations(hier, pol, pol, (;)) == 0        # ... with it they are excluded explicitly: legitimately unrefinable, not lag
    @test all(==(0x00), Array(BA._zoom_octant_mask(hier, pol, 1))[9, :])
end
end

@testset "mass_exponent: DM threshold factor (Enzo MinimumMassForRefinementLevelExponent)" begin
    p0 = BlockRefinementPolicy(; dthresh = 3.0, lmax = 18, dm_criterion = true, must_refine_lmax = 5)
    @test p0.mass_exponent === 0.0
    @test all(BA.dm_mass_factor(p0, l) === 1.0 for l in 0:18)                       # default: exactly 1 (bit-identical)
    @test Float32(p0.dthresh * 8.0^12) === Float32(p0.dthresh * 8.0^12 * BA.dm_mass_factor(p0, 12))
    pe = BlockRefinementPolicy(; dthresh = 3.0, lmax = 18, dm_criterion = true, must_refine_lmax = 5, mass_exponent = -0.3)
    @test all(BA.dm_mass_factor(pe, l) === 1.0 for l in 0:5)                         # l <= l0 untouched
    @test BA.dm_mass_factor(pe, 6) ≈ 2.0^(-0.3)
    @test BA.dm_mass_factor(pe, 18) ≈ 2.0^(-0.3 * 13)
    # cell MASS threshold = dthresh * 8^l * factor / 8^l (cell volume) = dthresh * 8^(e (l-l0)): -0.3 => each level the mass per cell drops by RefineBy^-0.3 = 2^-0.3 (Enzo convention)
    m(pol, l) = pol.dthresh * 8.0^l * BA.dm_mass_factor(pol, l) / 8.0^l
    @test m(pe, 9) / m(pe, 8) ≈ 2.0^(-0.3)
    @test m(pe, 5) == pe.dthresh
    @test BA.dm_mass_factor(BlockRefinementPolicy(; dthresh = 1.0, must_refine_lmax = 2, mass_exponent = 0.2), 4) ≈ 2.0^(0.2 * 2)   # positive exponent: sub-Lagrangian
end

# ── Lagrangian confinement of the DM criterion (conf_lmin): only the marked particles drive the DM flags at levels >= conf_lmin; default off is bit-identical
for BE in BACKENDS
@testset "DM criterion Lagrangian confinement (conf_lmin) [$BE]" begin
    hier = AMRHierarchy(; nbase = (16, 16, 16), B = 8, backend = BE, nsp = 0, T = Float32, gamma = 5/3, cfl = 0.3)
    init_base_level!(hier); build_level_tables!(hier, 0)
    set_ic!(hier, 0, x -> (0.9, 0.0, 0.0, 0.0, 1.0))
    be = BA.backend(BE); dv(x) = BA.to_device(be, Float32.(x), Float32)
    # two clumps: A (marked) in block (1,1,1) of the 2x2x2 blocks, B (unmarked) in the opposite block
    xa = [0.25 + 0.001 * i for i in 0:3]; xb = [0.75 + 0.001 * i for i in 0:3]
    px = vcat(xa, xb); py = vcat(fill(0.25, 4), fill(0.75, 4)); pz = py
    z8 = zeros(8)
    parts = (px = dv(px), py = dv(py), pz = dv(pz), vx = dv(z8), vy = dv(z8), vz = dv(z8))
    mass = dv(fill(1e-3, 8)); mark = Float32[1, 1, 1, 1, 0, 0, 0, 0]
    pol0 = BlockRefinementPolicy(; dthresh = 0.5, nbuf = 0, every = 1, lmax = 1, dm_criterion = true, dm_gas_weight = 0.0)
    pol1 = BlockRefinementPolicy(; dthresh = 0.5, nbuf = 0, every = 1, lmax = 1, dm_criterion = true, dm_gas_weight = 0.0, conf_lmin = 0)
    nblk(cnt) = count(>(0), cnt[hier.levels[1].live])
    f0, c0 = BA._criterion_flags(hier, 0, pol0; parts, mass_code = mass)
    @test nblk(c0) == 2                                                    # both clumps flag (unconfined)
    _, cd = BA._criterion_flags(hier, 0, pol0; parts, mass_code = mass, conf_parts = parts, conf_mass = mass .* dv(mark))
    @test cd == c0                                                         # conf_lmin off: kwargs ignored, identical flags
    _, c1 = BA._criterion_flags(hier, 0, pol1; parts, mass_code = mass, conf_parts = parts, conf_mass = mass .* dv(mark))
    @test nblk(c1) == 1 && sum(c1) < sum(c0)                               # confined: only the marked clump's block
    _, c2 = BA._criterion_flags(hier, 0, pol1; parts, mass_code = mass)    # no conf_parts supplied: unconfined
    @test c2 == c0
    pol3 = BlockRefinementPolicy(; dthresh = 0.5, nbuf = 0, every = 1, lmax = 1, dm_criterion = true, dm_gas_weight = 0.0, conf_lmin = 1)
    _, c3 = BA._criterion_flags(hier, 0, pol3; parts, mass_code = mass, conf_parts = parts, conf_mass = mass .* dv(mark))
    @test c3 == c0                                                         # level 0 < conf_lmin = 1: not confined
end
end
