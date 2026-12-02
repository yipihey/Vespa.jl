# ic-l29: the L28 host-diagnostic rewrites give the same numbers as the original loops (CPU).   julia test_diag_equiv.jl
using Test, Random
Random.seed!(3)
# 1. leaf-cell scan: the original top-level loop vs the type-stable helpers (copied from run_gas.jl)
function leaf_cell_idx(B, ng, nd, stride, live, cm_)
    out = Int[]
    @inbounds for sl in live, k in 0:B-1, j in 0:B-1, i in 0:B-1
        idx = (Int(sl) - 1) * stride + ((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1
        cm_[idx] != 0x00 && continue
        push!(out, idx)
    end
    return out
end
leaf_gas_density(Dh, Dsc_, ids, stride) = Float64[Float64(Dh[i]) * Float64(Dsc_[(i - 1) ÷ stride + 1]) for i in ids]
B = 4; ng = 2; nd = B + 2ng; stride = nd^3; cap = 9; live = Int32[3, 1, 7, 5]
cm = rand(UInt8, cap * stride) .* UInt8.(rand(Bool, cap * stride)); Dh = rand(Float32, cap * stride); Dsc = Float32.(2.0 .^ rand(-3:3, cap))
xg = Float64[]; fb = 0.157
for sl in live, k in 0:B-1, j in 0:B-1, i in 0:B-1
    idx = (Int(sl) - 1) * stride + ((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1; cm[idx] != 0x00 && continue
    push!(xg, Float64(Dh[idx]) * Float64(Dsc[sl]) / fb - 1)
end
ids = leaf_cell_idx(B, ng, nd, stride, live, cm)
@test leaf_gas_density(Dh, Dsc, ids, stride) ./ fb .- 1 == xg
# 2. contamination distances: device-style gather vs the host loop (positions with compensation, periodic wrap)
n = 5000; px = rand(Float32, n); cx = 1f-8 .* randn(Float32, n); py = rand(Float32, n); cy = 1f-8 .* randn(Float32, n); pz = rand(Float32, n); cz = 1f-8 .* randn(Float32, n)
hi = sort(randperm(n)[1:1200]); c = (0.5012, 0.4987, 0.5003); PCb = 3.1e4
ux = Float64.(px) .+ Float64.(cx); uy = Float64.(py) .+ Float64.(cy); uz = Float64.(pz) .+ Float64.(cz); dd = zeros(length(hi))
for (m, i) in enumerate(hi); a = ux[i] - c[1]; b = uy[i] - c[2]; g = uz[i] - c[3]; a -= round(a); b -= round(b); g -= round(g); dd[m] = sqrt(a^2 + b^2 + g^2) * PCb; end
ud(a, cc) = Float64.(a[hi]) .+ Float64.(cc[hi])
dx = ud(px, cx) .- c[1]; dy = ud(py, cy) .- c[2]; dz = ud(pz, cz) .- c[3]; dx = dx .- round.(dx); dy = dy .- round.(dy); dz = dz .- round.(dz)
@test sqrt.(dx .^ 2 .+ dy .^ 2 .+ dz .^ 2) .* PCb == dd
