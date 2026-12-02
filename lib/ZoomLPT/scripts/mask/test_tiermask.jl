# ic-l29: CPU unit test of the mask-shaped tiers: octree selection tiles the periodic box exactly; all-spherical selection is unchanged;
# the mask tiers hold exactly R_j \ R_{j-1}.   julia --project=../p10 test_tiermask.jl
using ZoomLPT, Test
const ZL = ZoomLPT
include(joinpath(@__DIR__, "..", "p12", "tiered.jl")); include(joinpath(@__DIR__, "..", "icfast", "fastsrc.jl"))
lmin = 5; N = 32; Lb = 64.0
levs = [ZL.MusicLevel(lmin, (0, 0, 0), (0, 0, 0), (N, N, N), Dict(:delta => zeros(N, N, N)))]
for k in 2:4
    o = (8, 8, 8); st = ntuple(a -> 2 * (levs[end].start[a] + o[a]), 3)
    push!(levs, ZL.MusicLevel(lmin + k - 1, o, st, (N, N, N), Dict(:delta => zeros(N, N, N))))
end
m = ZL.MusicFields(lmin, lmin + 3, Lb, 4, (0, 0, 0), levs); lm = m.levelmax
q_ref = collect(ZL.music_level_center(m, lm)); origin = ZL.lattice_origin(m, lm)
dxs(l) = Lb / 2.0^l
# mask on level 6: a 2x1x3 block of cells next to the centre
lvl = 6; c6 = Int.(floor.((Float64.(origin.idx2) ./ 2) ./ 4)) # level-6 cell containing the centre (origin level lm = 8)
cells = hcat([[c6[1]+i, c6[2]+j, c6[3]+k] for i in 0:1 for j in 0:0 for k in -1:1]...)
mk = build_tier_mask(cells, lvl; lmax=lm, K=2, dil=1, buf=1)
Rsph = 10 * dxs(lm - 2)
rin_s = Dict{Int,Float64}(8 => 0.0, 7 => 3 * dxs(7), 6 => 7 * dxs(6), 5 => Rsph)
rin_m = ZL.mask_rin!(Dict{Int,Any}(5 => Rsph), mk)
@testset "tiermask" begin
    geo = tiered_geometry(m; q_ref, origin, rin=rin_m)
    vol = sum(length(g.sel) * g.dx^3 for g in geo)
    @test isapprox(vol, Lb^3; rtol=1e-12)                       # exact tiling of the periodic box
    # all-spherical path is untouched (reference) and the generic selector reproduces it
    gs = tiered_geometry(m; q_ref, origin, rin=rin_s)
    @test isapprox(sum(length(g.sel) * g.dx^3 for g in gs), Lb^3; rtol=1e-12)
    for (il, lev) in enumerate(m.levels)
        l = lev.level; st = Int64.(ZL.music_true_start(m, l)); n = lev.n; dx = dxs(l)
        ax = [ZL.DeepDisp === nothing ? nothing : _axis_rel(origin, a, q_ref[a], l, dx, st[a] .+ (0:n[a]-1)) for a in 1:3]
        pax = il > 1 ? [_axis_rel(origin, a, q_ref[a], l - 1, 2dx, (st[a] .+ (0:n[a]-1)) .>> 1) for a in 1:3] : nothing
        sel = ZL.select_cells(l, Dict{Int,Any}(k => v for (k, v) in rin_s), st, n, ax, pax, dx, il > 1, Inf)
        @test sel == gs[il].sel
    end
    # tier content: level-8 cells = R_0, level-7 cells = R_1 \ R_0 (each cell's coarse cell)
    for (il, lev) in enumerate(m.levels)
        l = lev.level; l >= 7 || continue; g = geo[il]; n = g.n; st = g.start
        for e in g.sel
            q0 = e - 1; ii = (q0 % n[1] + 1, (q0 ÷ n[1]) % n[2] + 1, q0 ÷ (n[1] * n[2]) + 1)
            t = ntuple(a -> mod(st[a] + ii[a] - 1, 2^l) >> (l - lvl), 3)
            @test ZL.tier_of_mask_cell(mk, t...) == lm - l
        end
    end
    @test length(geo[end].sel) == 8^2 * length(mk.regions[1])     # level-8 cells = 4^3 per... (2 levels below the mask level: 4^3 = 64 fine cells per coarse cell)
end
@testset "erode/rim" begin
    cells = hcat([[i, j, k] for i in 0:5 for j in 0:5 for k in 0:5]...)
    R = build_tier_mask(cells .+ 100, 6; lmax=7, K=1, dil=0).regions[1]
    E1 = erode_region(R, 1); @test length(E1) == 4^3
    E2 = erode_region(R, 2); @test length(E2) == 2^3
    @test region_has(E1, 102, 102, 102) && !region_has(E1, 100, 102, 102)
    E = erode_region(dilate_region(R, 2), 2); @test length(E) == length(R) && all(region_has(E, (R.lo .+ Tuple(c) .- 1)...) for c in findall(R.inside))
end
@testset "make_rim_trim: the L28 call (real 2 R200 mask, 4 mask tiers, sim box 4, cosmological box 16384)" begin
    using HDF5
    f = "/zpool/nvme/data/tabel_scratch/deepzoom/gas/mask/c5b_lag2_cells.h5"
    if isfile(f)
        cells = h5open(h -> Int.(read(h["cells"])), f); m = build_tier_mask(cells, 24; lmax=28, K=4, dil=2, buf=2)
        x_c0 = [14432.27392578125, 2691.46484375, 364.42578125]; Lsim = 4.0; htop = Lsim / 128; Lbox = 16384.0
        rim = make_rim_trim(m, x_c0, Lsim, [0.04, 0.045, 0.05, 0.055, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8]; Lbox)
        # particles at the mask cell centres (box units: (abs - x_c0)/Lsim + 1/2)
        dm = Lbox / 2.0^24; P = [(c .+ 0.5) .* dm for c in eachcol(cells[:, 1:2000])]
        bx = [(p[1] - x_c0[1]) / Lsim + 0.5 for p in P]; by = [(p[2] - x_c0[2]) / Lsim + 0.5 for p in P]; bz = [(p[3] - x_c0[3]) / Lsim + 0.5 for p in P]
        t = @elapsed for l in 0:9                      # every AMR level of the run: marg = 3 (B/2 - 1 + nbuf) htop / 2^l, B = 8, nbuf = 2
            marg = 3 * (8 ÷ 2 - 1 + 2) * htop / 2.0^l
            for jm in (0, 1, 2, 3)
                k = rim(jm, marg, bx, by, bz); @test length(k) == length(bx)
            end
        end
        @test t < 30                                    # bounded by the mask array, not by marg / dm (= 480 cells at l = 0)
        # a margin of 0 keeps everything inside the tier-0 region (its own cells); a huge margin keeps nothing
        k0 = rim(0, 1e-9, bx, by, bz); @test all(k0)
        @test !any(rim(0, 0.47, bx, by, bz))
    end
end
