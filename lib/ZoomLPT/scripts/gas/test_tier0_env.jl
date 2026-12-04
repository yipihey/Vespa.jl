# CPU check: the buffered tier0_envelope (BlockAMR/src/zoom_gas.jl) == the previous implementation (git HEAD~) bit for bit.  julia test_tier0_env.jl
using Test, Random
src = normpath(joinpath(@__DIR__, "../../../BlockAMR/src/zoom_gas.jl"))
newtxt = read(src, String); oldtxt = read(`git -C $(dirname(src)) show ef17c598:lib/BlockAMR/src/zoom_gas.jl`, String)
grab(t, nm) = (i = findfirst("function tier0_envelope", t)[1]; j = findfirst("const _GASJFAC", t)[1]; replace(t[i:j-1], "function tier0_envelope" => "function $nm"))
include_string(Main, grab(oldtxt, "env_old")); include_string(Main, grab(newtxt, "env_new"))
Random.seed!(3)
for (n, comp, useix) in ((17_000_000, true, false), (50_000, false, false), (50_000, true, true), (3_000, false, true))
    P = (; px = 0.5f0 .+ 0.02f0 .* randn(Float32, n), py = 0.5f0 .+ 0.02f0 .* randn(Float32, n), pz = 0.5f0 .+ 0.02f0 .* randn(Float32, n))
    comp && (P = merge(P, (; cx = 1f-3 .* randn(Float32, n), cy = 1f-3 .* randn(Float32, n), cz = 1f-3 .* randn(Float32, n))))
    ix = useix ? sort!(randperm(n)[1:(2n ÷ 3)]) : nothing
    hz = (; parts = P, fine_idx = ix)
    for q in (0.99, 0.5)
        @test env_old(hz; q) == env_new(hz; q)
    end
end
println("TEST tier0_envelope OK")
