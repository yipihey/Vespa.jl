# ic-l29: block-sparse species crops: BlockArr == dense on stored blocks, NaN elsewhere; sampling and inv_jacobian_delta_blocks vs the dense versions.
using Test, Random, LinearAlgebra
import ZoomLPT; const SP = ZoomLPT.Species
@testset "BlockArr" begin
    Random.seed!(1); n = (50, 41, 37); B = 8; A = randn(Float32, n..., 3); S = randn(Float32, n...)
    nb = cld.(n, B); keep = falses(nb...); keep[2:5, 1:4, 2:4] .= true
    BA4 = SP.to_blockarr(A, B, keep); BA3 = SP.to_blockarr(S, B, keep)
    @test size(BA4) == size(A) && eltype(BA4) == Float32
    inb(i, j, k) = keep[(i-1)÷B+1, (j-1)÷B+1, (k-1)÷B+1]
    @test all((inb(i, j, k) ? BA3[i, j, k] == S[i, j, k] : isnan(BA3[i, j, k])) for i in 1:n[1], j in 1:n[2], k in 1:n[3])
    @test BA4[20, 10, 15, 2] == A[20, 10, 15, 2]
    # sampling equals the dense sampling where the whole stencil is stored
    X = [20.3, 24.7, 30.1]; Y = [12.2, 15.9, 11.0]; Z = [18.5, 20.2, 25.0]
    d = SP.cubic_sample!(zeros(3), S, X, Y, Z); b = SP.cubic_sample!(zeros(3), view(BA4, :, :, :, 1), X, Y, Z); b3 = SP.cubic_sample!(zeros(3), BA3, X, Y, Z)
    @test b3 == d && b == SP.cubic_sample!(zeros(3), view(A, :, :, :, 1), X, Y, Z)
    @test isnan(SP.cubic_sample(BA3, 4.0, 4.0, 4.0)) && isfinite(SP.cubic_sample(S, 4.0, 4.0, 4.0))
    # inv_jacobian_delta per block == dense away from the edge of the stored set
    psi = 0.01f0 .* randn(Float32, n..., 3); P = SP.to_blockarr(psi, B, keep); dn = SP.inv_jacobian_delta(psi, 0.5); sb = SP.inv_jacobian_delta_blocks(P, 0.5)
    inner = [(i, j, k) for i in 2B+1+3:5B-3, j in 1+3:4B-3, k in B+1+3:4B-3]
    @test all(sb[i, j, k] == dn[i, j, k] for (i, j, k) in inner)
    @test SP.brms(BA3) > 0 && SP.nstored(BA3) == count(keep) * B^3
end
@testset "block_mask_from_region" begin
    inside = falses(6, 5, 4); inside[2:4, 2:3, 2:3] .= true; lo = (100, 200, 300); ratio = 4; B = 8; pad = 6
    first_cell = (100 * 4 - 17, 200 * 4 - 9, 300 * 4 - 5); n = (90, 70, 60)
    keep = SP.block_mask_from_region(inside, lo, first_cell, n, B, ratio, pad)
    @test count(keep) > 0 && count(keep) < length(keep)
    @test all(keep[(i - 1) ÷ B + 1, (j - 1) ÷ B + 1, (k - 1) ÷ B + 1] for (i, j, k) in ((20, 14, 14), (13, 11, 11)))        # fine cells inside the region
end
@testset "inv_jacobian_delta allocation-free == det reference" begin
    Random.seed!(3); psi = 0.02f0 .* randn(Float32, 20, 18, 16, 3); dx = 0.7
    out = SP.inv_jacobian_delta(psi, dx)
    ref = zeros(Float32, 20, 18, 16); c = (1 / 12, -2 / 3, 0.0, 2 / 3, -1 / 12)
    for k in 3:14, j in 3:16, i in 3:18
        Jm = zeros(3, 3)
        for a in 1:3, (t, w) in enumerate(c); w == 0.0 && continue; o = t - 3; Jm[a, 1] += w * psi[i+o, j, k, a]; Jm[a, 2] += w * psi[i, j+o, k, a]; Jm[a, 3] += w * psi[i, j, k+o, a]; end
        Jm ./= dx; for a in 1:3; Jm[a, a] += 1; end; ref[i, j, k] = Float32(1 / det(Jm) - 1)
    end
    @test maximum(abs.(out[3:18, 3:16, 3:14] .- ref[3:18, 3:16, 3:14])) < 2e-6
end
