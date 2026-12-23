# toy 2: production-like nesting (equal boxes, pad ring), mask-shaped sparse sets vs dense.  julia sp_toy2.jl <B> <H> <lsp> <rough 0|1>
using Printf, KernelAbstractions, CUDA
include(joinpath(@__DIR__, "../../src/m2g_ic.jl")); using .M2GIC
include(joinpath(@__DIR__, "../../src/m2g_sparse.jl")); using .M2GSP
using HDF5: attributes
include(joinpath(@__DIR__, "sp_geom.jl"))
const MG_ = M2GIC.M2GMG
B = parse(Int, ARGS[1]); H = parse(Int, ARGS[2]); lsp = parse(Int, ARGS[3]); rough = ARGS[4] == "1"
T = Float64; be = CUDABackend(); lmin = 7; lmax = 13
geos = Dict{Int,Any}(7 => MG_.Geo((128, 128, 128), (0, 0, 0)), 8 => MG_.Geo((96, 96, 96), (32, 32, 32)))
for L in 9:lmax; geos[L] = MG_.Geo((96, 96, 96), (24, 24, 24)); end      # 96 = 2*48: parent cells 24..72 covered (fine 96 = 48 parent cells)
geos = Dict{Int,MG_.Geo}(k => v for (k, v) in geos)
absoff = Dict(7 => (0, 0, 0)); for L in 8:lmax; absoff[L] = ntuple(a -> 2 * absoff[L-1][a] + 2 * geos[L].off[a], 3); end
fa(x, y, z) = sin(2π * x) * cos(2π * 2y) + 0.5 * cos(2π * (x + z)) + 0.3 * sin(2π * 3z) * sin(2π * y)
function fint(L)
    n = geos[L].n; o = absoff[L]
    A = zeros(n[3], n[2], n[1]); for i in 1:n[1], j in 1:n[2], k in 1:n[3]
        A[k, j, i] = fa((o[1] + i - 0.5) / 2^L, (o[2] + j - 0.5) / 2^L, (o[3] + k - 0.5) / 2^L) * (L == lmin ? 1.0 : 2.0^(L - lmin) * 0.1)
        rough && (h = hash((L, o[1] + i, o[2] + j, o[3] + k)); A[k, j, i] += 0.3 * ((h % 20001) / 10000 - 1))
    end
    A .-= sum(A) / length(A) * (L == lmin ? 1 : 0); A
end
mg = MG_.make_mg(be, T, lmin, lmax, geos)
for L in lmin:lmax; MG_.set_f!(mg, L, T.(fint(L))); end
ENV["M2G_FORCE"] = "5,5"
nd = MG_.solve!(mg)
cellsfn(L) = (n = geos[L].n; lo = ntuple(a -> n[a] ÷ 2 - 8, 3); hi = ntuple(a -> n[a] ÷ 2 + 8, 3); L < lmax - 1 ? Matrix{Int}(undef, 3, 0) : hcat([[i, j, k] for i in lo[1]:hi[1], j in lo[2]:hi[2], k in lo[3]:hi[3]]...))
D = mask_tiles(cellsfn, geos, lsp, lmax, B, H)
sl = Dict(L => M2GSP.make_slev(geos[L].n, B, D[L]) for L in lsp:lmax)
for L in lsp:lmax; @printf("L%d tiles %d of %d\n", L, length(sl[L].it), prod(cld.(geos[L].n, B))); end
ms = M2GSP.make_mgs(be, T, lmin, lmax, geos, sl)
for L in lmin:lmax
    haskey(sl, L) ? M2GSP.set_ta!(ms.f[L+1], sl[L], T.(fint(L))) : MG_.set_f!(ms, L, T.(fint(L)))
end
ENV["M2G_PSIL"] = "1"
M2GSP.solve_sp!(ms; tag="mask")
for L in lsp:lmax
    n = geos[L].n
    Ud = Float64.(Array(mg.u[L+1])[MG_.NB+1:MG_.NB+n[3], MG_.NB+1:MG_.NB+n[2], MG_.NB+1:MG_.NB+n[1]])
    Us = M2GSP.get_ta(ms.u[L+1], sl[L]); msk = .!isnan.(Us); d = (Us .- Ud)[msk]
    @printf("mask L%d  cells %d  rel rms diff %.3e\n", L, count(msk), sqrt(sum(abs2, d) / sum(abs2, Ud[msk])))
end
