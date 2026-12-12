# test_plmax.jl — BAM_PLMAX: configurable particle coupling depth, wide (Int128) block keys, double-float (px + cx) fine-level deposits/gathers.
#   * BAM_PLMAX unset == the 21-bit default == a higher value, BITWISE (levels <= default never touch the fine kernels); lowering clamps the gather;
#   * keys: Int64 up to the 21-bit lattice, Int128 beyond; pack/lookup round trip;
#   * the fine kernels (forced onto levels >= 2 with BAM_PFINE=2 at test scale): mass conservation, CIC vs a Float64 reference using the low parts, force antisymmetry.
using Random
const BA = BlockAMR

function _plmax_hier(BE)
    hier = AMRHierarchy(; nbase = (32, 32, 32), B = 16, backend = BE, ng = 3)
    lev0 = init_base_level!(hier)
    for cz in 0:1, cy in 0:1, cx in 0:1                      # level 1: the central cube, level-1 cells [16,48)^3 (x in [0.25, 0.75))
        p = lev0.byorigin[(UInt128(cx * 16), UInt128(cy * 16), UInt128(cz * 16))]
        add_block!(hier, 1, p, (cx == 0 ? 8 : 0, cy == 0 ? 8 : 0, cz == 0 ? 8 : 0))
    end
    build_level_tables!(hier, 0); build_level_tables!(hier, 1)
    c1 = hier.levels[2].byorigin[(UInt128(16), UInt128(16), UInt128(16))]
    add_block!(hier, 2, c1, (8, 8, 8))                       # level 2: cells [48,64)^3 of 128 (x in [0.375, 0.5)), ghosts inside level 1
    build_level_tables!(hier, 2)
    return hier
end
function _setphi!(hier, f)       # cell-centred φ(x) on every live block incl. ghosts (global lattice coordinates, no wrap: interior test)
    for l in 0:length(hier.levels) - 1
        lev = hier.levels[l + 1]; isempty(lev.live) && continue
        h = zeros(Float32, lev.cap * lev.stride); Nl = 32 * 2^l
        for s in lev.live
            m = lev.meta[s]; base = (Int(s) - 1) * lev.stride
            for k in 1:lev.nd, j in 1:lev.nd, i in 1:lev.nd
                x = ntuple(d -> (Float64(m.origin[d]) + (i, j, k)[d] - 1 - lev.ng + 0.5) / Nl, 3)
                h[base + ((k - 1) * lev.nd + (j - 1)) * lev.nd + (i - 1) + 1] = Float32(f(x...))
            end
        end
        copyto!(lev.phi, h)
    end
end
function _dmcells(hier, l, hdm)           # Dict (global cell) => density, active cells only
    lev = hier.levels[l + 1]; out = Dict{NTuple{3,Int},Float64}()
    for s in lev.live
        m = lev.meta[s]; base = (Int(s) - 1) * lev.stride
        for k in 1:hier.B, j in 1:hier.B, i in 1:hier.B
            out[(Int(m.origin[1]) + i - 1, Int(m.origin[2]) + j - 1, Int(m.origin[3]) + k - 1)] =
                Float64(hdm[base + ((lev.ng + k - 1) * lev.nd + (lev.ng + j - 1)) * lev.nd + (lev.ng + i - 1) + 1])
        end
    end
    return out
end
function _cicref(x64, y64, z64, m, N, dx)
    ref = Dict{NTuple{3,Int},Float64}()
    for p in eachindex(x64)
        g = (x64[p], y64[p], z64[p]) .* N .- 0.5; i0 = floor.(Int, g); f = g .- i0
        for c3 in 0:1, c2 in 0:1, c1 in 0:1
            w = (c1 == 0 ? 1 - f[1] : f[1]) * (c2 == 0 ? 1 - f[2] : f[2]) * (c3 == 0 ? 1 - f[3] : f[3])
            key = (i0[1] + c1, i0[2] + c2, i0[3] + c3); ref[key] = get(ref, key, 0.0) + m[p] / dx^3 * w
        end
    end
    return ref
end
function _withenv(f, kv...)
    old = [get(ENV, k, nothing) for (k, _) in kv]
    for (k, v) in kv; v === nothing ? delete!(ENV, k) : (ENV[k] = v); end
    try; return f(); finally
        for ((k, _), o) in zip(kv, old); o === nothing ? delete!(ENV, k) : (ENV[k] = o); end
    end
end

@testset "BAM_PLMAX keys: Int64 / Int128 selection, packing, lookup" begin
    hier = AMRHierarchy(; nbase = (32, 32, 32), B = 16, backend = :cpu)
    @test BA._plmax_default(hier) == 20
    @test BA._pkey_type(hier, 20) === Int64         # 32 * 2^20 / 16 = 2^21 lattice sites: still fits 21 bits
    @test BA._pkey_type(hier, 21) === Int128
    a, b, c = 3_000_000, 5, 4_194_303               # > 2^21 coordinates: only the wide key holds them
    k = BA._mkkey(Int128, a, b, c)
    @test (k & (Int128(1) << 42 - 1), (k >> 42) & (Int128(1) << 42 - 1), k >> 84) == (a, b, c)
    @test BA._mkkey(Int64, 7, 8, 9) == 7 | (8 << 21) | (9 << 42)
    keys_ = sort([BA._mkkey(Int128, rand(1:4_000_000), rand(1:4_000_000), rand(1:4_000_000)) for _ in 1:200])
    slots = Int32.(1:200)
    @test all(i -> BA._lookup_slot(keys_, slots, Int32(200), keys_[i]) == i, 1:200)
    @test BA._lookup_slot(keys_, slots, Int32(200), BA._mkkey(Int128, 1, 1, 1)) == 0      # absent key
end

for BE in BACKENDS
@testset "BAM_PLMAX: unset == default == higher (bitwise); lower clamps [$BE]" begin
    hier = _plmax_hier(BE); be = hier.be
    @test _withenv(() -> BA.particle_lmax(hier), "BAM_PLMAX" => nothing) == 20
    @test _withenv(() -> BA.particle_lmax(hier), "BAM_PLMAX" => "20") == 20
    @test _withenv(() -> BA.particle_lmax(hier), "BAM_PLMAX" => "40") == 25      # capped: N = 32*2^l < 2^31
    @test _withenv(() -> BA.particle_lmax(hier), "BAM_PLMAX" => "15") == 15
    rng = MersenneTwister(5); n = 3000
    xs = Float32.(0.395 .+ 0.09 .* rand(rng, n)); ys = Float32.(0.395 .+ 0.09 .* rand(rng, n)); zs = Float32.(0.395 .+ 0.09 .* rand(rng, n))
    ms = Float32.(1e-6 .* (0.5 .+ rand(rng, n)))
    mkp() = (px = to_device(be, xs, Float32), py = to_device(be, ys, Float32), pz = to_device(be, zs, Float32))
    _setphi!(hier, (x, y, z) -> cos(2π * x) * cos(2π * y) * cos(2π * z))
    function run()
        out = Dict{Symbol,Any}()
        for l in 1:2
            deposit_particles_level!(hier, l, mkp(); mass_code = to_device(be, ms, Float32)); out[Symbol(:dm, l)] = copy(Array(hier.levels[l + 1].dm))
        end
        ax = device_zeros(be, Float32, (n,)); ay = device_zeros(be, Float32, (n,)); az = device_zeros(be, Float32, (n,))
        gather_accel_particles!(hier, mkp(), ax, ay, az; lmax_dm = 2); out[:a] = (Array(ax), Array(ay), Array(az))
        plev = device_zeros(be, UInt8, (n,)); BA.particle_levels!(hier, mkp(), plev; lmax_dm = 2); out[:plev] = Array(plev)
        return out
    end
    r0 = _withenv(run, "BAM_PLMAX" => nothing, "BAM_PFINE" => nothing)
    r1 = _withenv(run, "BAM_PLMAX" => "20", "BAM_PFINE" => nothing)
    r2 = _withenv(run, "BAM_PLMAX" => "23", "BAM_PFINE" => nothing)
    for r in (r1, r2); @test r[:dm1] == r0[:dm1] && r[:dm2] == r0[:dm2] && r[:a] == r0[:a] && r[:plev] == r0[:plev]; end
    @test all(==(0x02), r0[:plev])                                   # every particle sits in a level-2 block
    r3 = _withenv(run, "BAM_PLMAX" => "1", "BAM_PFINE" => nothing)   # lower: particles couple only to levels <= 1
    @test all(==(0x01), r3[:plev]) && r3[:a] != r0[:a]
end

@testset "fine (double-float) kernels at levels >= BAM_PFINE [$BE]" begin
    hier = _plmax_hier(BE); be = hier.be
    rng = MersenneTwister(9); n = 4000
    x64 = 0.395 .+ 0.09 .* rand(rng, n); y64 = 0.395 .+ 0.09 .* rand(rng, n); z64 = 0.395 .+ 0.09 .* rand(rng, n)
    m64 = 1e-6 .* (0.5 .+ rand(rng, n)); ms = Float32.(m64)
    # hi parts displaced by up to 0.4 cell so the low part carries real information (mimics the compensated store at a quantum >> cell)
    dsp = 0.4 / 128
    hx = Float32.(x64 .+ dsp .* (2 .* rand(rng, n) .- 1)); hy = Float32.(y64 .+ dsp .* (2 .* rand(rng, n) .- 1)); hz = Float32.(z64 .+ dsp .* (2 .* rand(rng, n) .- 1))
    lx = Float32.(x64 .- Float64.(hx)); ly = Float32.(y64 .- Float64.(hy)); lz = Float32.(z64 .- Float64.(hz))
    D(a) = to_device(be, a, Float32)
    parts_df = (px = D(hx), py = D(hy), pz = D(hz), cx = D(lx), cy = D(ly), cz = D(lz))
    parts_hi = (px = D(hx), py = D(hy), pz = D(hz))
    dx2 = BA.level_dx(hier, 2)
    _withenv("BAM_PFINE" => "2") do
        deposit_particles_level!(hier, 2, parts_df; mass_code = D(ms)); hdm = copy(Array(hier.levels[3].dm))
        cells = _dmcells(hier, 2, hdm); ref = _cicref(x64, y64, z64, Float64.(ms), 128, dx2)
        peak = maximum(values(ref))
        worst = maximum(abs(get(cells, k, 0.0) - get(ref, k, 0.0)) for k in union(keys(cells), keys(ref)) if all(i -> 48 <= k[i] < 64, 1:3))
        @test worst < 2e-6 * peak                                          # Float32 ulp-level vs the Float64 reference at the TRUE position
        @test isapprox(sum(values(cells)) * dx2^3, sum(ms); rtol = 1e-5)    # mass conserved (all 8 corners inside the block)
        # the wide Int128 key table gives the identical deposit and gather (forced: BAM_PKEY128=1; on a real run it is selected when the lattice exceeds 21 bits)
        lev2 = hier.levels[3]; dm64 = copy(Array(lev2.dm))
        deposit_particles_level!(hier, 2, parts_df; mass_code = D(ms)); dm64 = copy(Array(lev2.dm))
        delete!(lev2.tabs, :pkey); delete!(lev2.tabs, :pslot)
        _withenv("BAM_PKEY128" => "1") do
            deposit_particles_level!(hier, 2, parts_df; mass_code = D(ms))
            @test eltype(lev2.tabs[:pkey]) === Int128
            @test copy(Array(lev2.dm)) == dm64
        end
        delete!(lev2.tabs, :pkey); delete!(lev2.tabs, :pslot)
        # the hi part alone (no low part) is the quantised position: visibly worse than with the low part
        deposit_particles_level!(hier, 2, parts_hi; mass_code = D(ms)); c_hi = _dmcells(hier, 2, copy(Array(hier.levels[3].dm)))
        w_hi = maximum(abs(get(c_hi, k, 0.0) - get(ref, k, 0.0)) for k in keys(ref) if all(i -> 48 <= k[i] < 64, 1:3))
        @test w_hi > 20 * worst
        # scalar mass
        deposit_particles_level!(hier, 2, parts_df; mass_code = 1.0e-6)
        @test isapprox(sum(values(_dmcells(hier, 2, copy(Array(hier.levels[3].dm))))) * dx2^3, 1.0e-6 * n; rtol = 1e-5)
    end
    # force: φ = g·x  =>  a = -g for every particle (order 2 and 4, interior of the level-2 block); level classification
    _setphi!(hier, (x, y, z) -> 0.3x - 0.2y + 0.1z)
    _withenv("BAM_PFINE" => "2") do
        for order in (2, 4)
            ax = device_zeros(be, Float32, (n,)); ay = device_zeros(be, Float32, (n,)); az = device_zeros(be, Float32, (n,))
            gather_accel_particles!(hier, parts_df, ax, ay, az; lmax_dm = 2, order)
            @test maximum(abs.(Array(ax) .+ 0.3f0)) < 3e-4 && maximum(abs.(Array(ay) .- 0.2f0)) < 3e-4 && maximum(abs.(Array(az) .+ 0.1f0)) < 3e-4
        end
        plev = device_zeros(be, UInt8, (n,)); BA.particle_levels!(hier, parts_df, plev; lmax_dm = 2); @test all(==(0x02), Array(plev))
    end
    # force antisymmetry: φ = ½ k |x - xc|², xc on a level-2 face: mirrored particles feel equal and opposite accelerations
    xc = 56 / 128; k = 5.0
    _setphi!(hier, (x, y, z) -> 0.5 * k * ((x - xc)^2 + (y - xc)^2 + (z - xc)^2))
    d = (rand(rng, 500) .+ 0.1) .* 0.02; e = (rand(rng, 500) .- 0.5) .* 0.02; f = (rand(rng, 500) .- 0.5) .* 0.02
    function splitp(v); h = Float32.(v); (h, Float32.(v .- Float64.(h))); end
    A = [splitp(xc .+ d), splitp(xc .+ e), splitp(xc .+ f)]; Bm = [splitp(xc .- d), splitp(xc .- e), splitp(xc .- f)]
    mk2(P) = (px = D(P[1][1]), py = D(P[2][1]), pz = D(P[3][1]), cx = D(P[1][2]), cy = D(P[2][2]), cz = D(P[3][2]))
    _withenv("BAM_PFINE" => "2") do
        function acc(P); ax = device_zeros(be, Float32, (500,)); ay = device_zeros(be, Float32, (500,)); az = device_zeros(be, Float32, (500,))
            gather_accel_particles!(hier, mk2(P), ax, ay, az; lmax_dm = 2); (Array(ax), Array(ay), Array(az)); end
        aA = acc(A); aB = acc(Bm)
        for c in 1:3; @test maximum(abs.(aA[c] .+ aB[c])) < 2e-3 * k * 0.02 + 1e-6; end
        @test maximum(abs.(aA[1] .+ k .* d)) < 5e-3 * k * 0.02 + 1e-5     # and equal to the analytic -k (x - xc)
    end
end
end
