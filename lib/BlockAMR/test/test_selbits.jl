# ic-l29: compact static selections (selmask: per-level mass vector; selbits: ONE byte per particle + a shared mass scratch) select exactly the particles of the gathered reference, with a rim trim.
#   <julia> --project=lib/BlockAMR/test lib/BlockAMR/test/test_selbits.jl
using BlockAMR, Test, Statistics
const BA = BlockAMR
let src = read(joinpath(@__DIR__, "test_overlap.jl"), String); eval(Meta.parse("begin\n" * src[1:first(findfirst("function _run_hz", src))-1] * "\nend")); end
@testset "static selections: gathered == selmask == selbits [cpu]" begin
    function setup(; kw...)
        hz = _make_hz(:cpu; dyn = false); np = length(hz.parts.px); htop = hz.L / hz.N; L = hz.L
        rad = [sqrt((Float64(hz.parts.px[i]) - 0.5)^2 + (Float64(hz.parts.py[i]) - 0.5)^2 + (Float64(hz.parts.pz[i]) - 0.5)^2) * L for i in 1:np]
        q = quantile(rad, [0.0, 0.3, 0.7]); tier = [r < q[2] ? 0 : (r < q[3] ? 1 : 2) for r in rad]
        BA.set_tiers!(hz, tier; drive = tier .== 0)
        hz.policy = BlockRefinementPolicy(; dthresh = 2.0, nbuf = 2, every = 2, lmax = 2, dm_criterion = true, must_refine_lmax = 1)
        r0 = maximum(rad[tier .== 0]); r_out = [r0, r0 + 0.3, r0 + 0.6]
        rim = (jm, marg, x, y, z) -> [sqrt((x[e] - 0.5)^2 + (y[e] - 0.5)^2 + (z[e] - 0.5)^2) * L <= r_out[jm+1] - marg for e in eachindex(x)]
        BA.set_tier_refinement!(hz, [htop / 1.5, 2htop, 4htop]; rtier = Int8.(tier), r_out, rim, marg_fac = 0.05, kw...)
        return hz
    end
    function members(hz, l)         # sorted multiset of (x, y, z, m) of the driving particles with m > 0
        t = BA._TIERREF[hz]; sp = t.static_parts(l); m = t.static_mass(l)
        mv = m isa AbstractVector ? collect(m) : fill(Float32(m), length(sp.px))
        sort!([(sp.px[i], sp.py[i], sp.pz[i], mv[i]) for i in eachindex(sp.px) if mv[i] > 0])
    end
    ref = setup(); a = setup(; selmask = true); b = setup(; selbits = true)
    for l in 0:1
        r = members(ref, l); @test !isempty(r); @test members(a, l) == r; @test members(b, l) == r
    end
    # frozen at the IC positions: moving the live particles afterwards changes nothing (the mask modes must not alias the live arrays)
    r0 = [members(ref, l) for l in 0:1]
    for hz in (ref, a, b); hz.parts.px .+= 0.013f0; end
    for l in 0:1; @test members(ref, l) == r0[l+1]; @test members(a, l) == r0[l+1]; @test members(b, l) == r0[l+1]; end
end
