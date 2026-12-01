# ic-l29: set_tier_refinement!(...; rim) (mask-shaped tiers) — a `rim` callback that reproduces the radial trim selects exactly the static particles of the `r_out` path (resident store).
#   <julia> --project=lib/BlockAMR/test lib/BlockAMR/test/test_rim.jl
using BlockAMR, Test, Statistics
const BA = BlockAMR; BACKENDS = (:cpu,)
let src = read(joinpath(@__DIR__, "test_overlap.jl"), String); eval(Meta.parse("begin\n" * src[1:first(findfirst("function _run_hz", src))-1] * "\nend")); end
@testset "set_tier_refinement! rim == r_out trim [cpu]" begin
    function setup(; r_out = nothing, rim = nothing)       # marg_fac 0.05: the default trim margin (15 htop) exceeds this synthetic domain
        hz = _make_hz(:cpu; dyn = false); np = length(hz.parts.px); htop = hz.L / hz.N
        rad = [sqrt((Float64(hz.parts.px[i]) - 0.5)^2 + (Float64(hz.parts.py[i]) - 0.5)^2 + (Float64(hz.parts.pz[i]) - 0.5)^2) * hz.L for i in 1:np]
        q = quantile(rad, [0.0, 0.3, 0.7]); tier = [r < q[2] ? 0 : (r < q[3] ? 1 : 2) for r in rad]
        BA.set_tiers!(hz, tier; drive = tier .== 0)
        hz.policy = BlockRefinementPolicy(; dthresh = 2.0, nbuf = 2, every = 2, lmax = 2, dm_criterion = true, must_refine_lmax = 1)
        BA.set_tier_refinement!(hz, [htop / 1.5, 2htop, 4htop]; rtier = Int8.(tier), r_out, rim, marg_fac = 0.05)
        return hz, tier, rad
    end
    hz0, tier, rad = setup()
    r0 = maximum(rad[tier .== 0]); r_out = [r0, r0 + 0.3, r0 + 0.6]
    L = hz0.L
    ref, _, _ = setup(; r_out)
    rim = (jm, marg, x, y, z) -> [sqrt((x[e] - 0.5)^2 + (y[e] - 0.5)^2 + (z[e] - 0.5)^2) * L <= r_out[jm+1] - marg for e in eachindex(x)]
    got, _, _ = setup(; rim)
    for l in 0:1
        a = BA._TIERREF[ref].static_parts(l); b = BA._TIERREF[got].static_parts(l)
        @test length(a.px) == length(b.px) && Array(a.px) == Array(b.px)
    end
    none, _, _ = setup()
    @test length(BA._TIERREF[ref].static_parts(0).px) < length(BA._TIERREF[none].static_parts(0).px)
end
