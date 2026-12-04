# large-block (slab-like) path vs the 64^3 block path on the same cells, and both vs the dense chain.  usage: julia -t 16 --project=../p10 test_bigblock_vs_blocks.jl <meta> <ddchain> <l0> <lt> [BIG=192]
using Serialization, Printf, Statistics, Random, ZoomLPT, Panphasia, KernelAbstractions, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; Random.seed!(21); FFTW.set_num_threads(8)
dn, ddir, l0, lt = ARGS[1], ARGS[2], parse(Int, ARGS[3]), parse(Int, ARGS[4]); BIG = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 192
DS = 157.7502; BL.HPSCALE[] = DS; ch = BL.bl_context(dn; l_base=l0, order=1)
d0 = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l0))); dd = deserialize(joinpath(ddir, @sprintf("L%02d.jls", lt)))
ab(A, V) = [DS .* Float64.(permutedims(A[:, :, :, k] .+ Float32(V[k]), (3, 2, 1))) for k in 1:3]
ch.base[l0] = (; lo=Tuple(Int.(ch.mt.lev[l0].p_abs)), psi=ab(d0.psi, d0.V), psi2=Vector{Array{Float64,3}}(), T=Vector{Array{Float64,3}}())
org = ch.mt.lev[lt].p_abs; n = dd.n; refall = ab(dd.psi, dd.V); lo = ntuple(a -> org[a] + div(n[a], 2) - BIG ÷ 2, 3)
rms(x) = sqrt(mean(abs2, x)); mrm(x) = x .- mean(x); rel(a, b) = sqrt(sum(rms(mrm(x) .- mrm(y))^2 for (x, y) in zip(a, b)) / sum(rms(mrm(y))^2 for y in b))
ix = ntuple(a -> lo[a] - org[a] + 1, 3); ref = [r[ix[3]:ix[3]+BIG-1, ix[2]:ix[2]+BIG-1, ix[1]:ix[1]+BIG-1] for r in refall]
t0 = time(); big = BL.fields_region(ch, lt, lo, lo .+ (BIG - 1), [:psi])[:psi]; tb = time() - t0
small = [zeros(BIG, BIG, BIG) for _ in 1:3]; t0 = time(); nbk = BIG ÷ 64
for bz in 0:nbk-1, by in 0:nbk-1, bx in 0:nbk-1
    l1 = lo .+ (64 * bx, 64 * by, 64 * bz); f = BL.fields_region(ch, lt, l1, l1 .+ 63, [:psi])[:psi]
    for c in 1:3; small[c][64bz+1:64bz+64, 64by+1:64by+64, 64bx+1:64bx+64] .= f[c]; end
end; ts = time() - t0
@printf("BIG=%d region, level L%d: one big block %.1f s ; %d blocks of 64^3 %.1f s\n", BIG, lt, tb, nbk^3, ts)
@printf("big vs 64-blocks (same cells): rel rms diff %.2e ; big vs dense %.2e ; 64-blocks vs dense %.2e\n", rel(big, small), rel(big, ref), rel(small, ref))
