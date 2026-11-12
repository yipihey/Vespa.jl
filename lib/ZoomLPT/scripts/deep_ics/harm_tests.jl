# P1d unit test of the harmonic outside-field representation: point sources outside a cube footprint, exact psi/T, fit -> fine-grid evaluation.
#   julia --project=.. -t 8 harm_tests.jl
include(joinpath(@__DIR__, "..", "..", "src", "deepdisp.jl")); using .DeepDisp, Random, Statistics, Printf, LinearAlgebra
using .DeepDisp: harmfit_eval, harm_basis
BLAS.set_num_threads(8)
Random.seed!(3)
n = 34; hc = 1.0
srcs = Vector{NTuple{3,Float64}}(); ms = Float64[]
while length(srcs) < 400
    p = (rand() * 5 - 1.5) * n .* (1, 1, 1) |> collect; p = [(rand() * 4 - 1.5) * n for _ in 1:3]
    all(0 .< p .< n) && continue
    # keep at least 1 cell outside the cube faces
    d = maximum(max.(-p, p .- n)); d < 0.6 && continue
    push!(srcs, Tuple(p)); push!(ms, randn())
end
function exact(x)
    ψ = zeros(3); T = zeros(6)
    for (s, m) in zip(srcs, ms)
        r = x .- collect(s); r2 = sum(abs2, r); r1 = sqrt(r2)
        ψ .+= -m / (4π) .* r ./ r1^3
        T .+= -m / (4π) .* [3r[1]^2 - r2, 3r[2]^2 - r2, 3r[3]^2 - r2, 3r[1] * r[2], 3r[1] * r[3], 3r[2] * r[3]] ./ r1^5
    end
    return ψ, T
end
Bpsi = [zeros(n, n, n) for _ in 1:3]; BT = [zeros(n, n, n) for _ in 1:6]
for i in 1:n, j in 1:n, k in 1:n
    ψ, T = exact([i - 0.5, j - 0.5, k - 0.5])
    for d in 1:3; Bpsi[d][i, j, k] = ψ[d]; end
    for q in 1:6; BT[q][i, j, k] = T[q]; end
end
# fine grid = 2n cells (cell centres at (i-0.5)/2 in coarse units)
fn = (2n, 2n, 2n); cen = n / 2; s = n / 2
println("harmonic basis dimension for D+1 = 17: ", harm_basis(17).nnull, " (expected 324)")
ptsel = [(x, y, z) for x in 1:4:2n for y in 1:4:2n for z in 1:4:2n]
for D in (8, 12, 16)
    t = @elapsed ψf, Tf = harmfit_eval(Bpsi, BT, (n, n, n), (0, 0, 0), (0, 0, 0), fn, hc; D)
    rows = []
    for (rlo, rhi) in ((0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.5))
        e2 = 0.0; v2 = 0.0; e2T = 0.0; v2T = 0.0; cnt = 0
        for (x, y, z) in ptsel
            pos = [(x - 0.5) / 2, (y - 0.5) / 2, (z - 0.5) / 2]; r = norm(pos .- cen) / s
            (rlo <= r < rhi) || continue
            ψ, T = exact(pos)
            e2 += sum(abs2, [ψf[d][x, y, z] - ψ[d] for d in 1:3]); v2 += sum(abs2, ψ)
            e2T += sum(abs2, [Tf[q][x, y, z] - T[q] for q in 1:6]); v2T += sum(abs2, T); cnt += 1
        end
        push!(rows, @sprintf("r[%.1f,%.1f): psi %.1e T %.1e", rlo, rhi, sqrt(e2 / v2), sqrt(e2T / v2T)))
    end
    println("D=$D (", round(t, digits=1), " s): ", join(rows, " | "))
end
