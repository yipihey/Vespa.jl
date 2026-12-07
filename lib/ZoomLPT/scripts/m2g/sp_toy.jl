# Stage A toy: sparse MG on full-box tiles vs dense MG (same hierarchy, random smooth f).   julia sp_toy.jl [Float64|Float32] [B]
using Printf, KernelAbstractions, CUDA
include(joinpath(@__DIR__, "../../src/m2g_ic.jl")); using .M2GIC
include(joinpath(@__DIR__, "../../src/m2g_sparse.jl")); using .M2GSP
const MG_ = M2GIC.M2GMG
T = length(ARGS) >= 1 && ARGS[1] == "Float32" ? Float32 : Float64; B = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 16
be = CUDABackend(); lmin = 5; lmax = 8
# nested boxes (n, off in parent cells)
geos = Dict(5 => MG_.Geo((32, 32, 32), (0, 0, 0)), 6 => MG_.Geo((40, 40, 40), (12, 12, 12)), 7 => MG_.Geo((48, 44, 52), (8, 8, 8)), 8 => MG_.Geo((56, 48, 56), (8, 6, 8)))
absoff = Dict(5 => (0, 0, 0)); for L in 6:8; absoff[L] = ntuple(a -> 2 * absoff[L-1][a] + 2 * geos[L].off[a], 3); end
# f_L(cell) = smooth analytic function of the absolute position, zero mean over the level-5 box
fa(x, y, z) = sin(2π * x) * cos(2π * 2y) + 0.5 * cos(2π * (x + z)) + 0.3 * sin(2π * 3z) * sin(2π * y)
function fint(L)
    n = geos[L].n; o = L == lmin ? (0, 0, 0) : absoff[L]
    A = zeros(n[3], n[2], n[1]); for i in 1:n[1], j in 1:n[2], k in 1:n[3]
        A[k, j, i] = fa((o[1] + i - 0.5) / 2^L, (o[2] + j - 0.5) / 2^L, (o[3] + k - 0.5) / 2^L)
    end; A
end
mg = MG_.make_mg(be, T, lmin, lmax, geos)
for L in lmin:lmax; MG_.set_f!(mg, L, T.(fint(L))); end
ENV["M2G_FORCE"] = "7,7"
nd = MG_.solve!(mg); println("dense: ", nd)
sl = Dict(L => M2GSP.make_slev(geos[L].n, B, M2GSP.full_tiles(geos[L].n, B)) for L in 6:lmax)
ms = M2GSP.make_mgs(be, T, lmin, lmax, geos, sl)
MG_.set_f!(ms, lmin, T.(fint(lmin)))
for L in 6:lmax; M2GSP.set_ta!(ms.f[L+1], sl[L], T.(fint(L))); end
ns = M2GSP.solve_sp!(ms); println("sparse: ", ns)
for L in lmin:lmax
    g = geos[L]; n = L == lmin ? (32, 32, 32) : g.n
    Ud = Float64.(Array(mg.u[L+1])[MG_.NB+1:MG_.NB+n[3], MG_.NB+1:MG_.NB+n[2], MG_.NB+1:MG_.NB+n[1]])
    Us = L == lmin ? Float64.(Array(ms.u[L+1])[MG_.NB+1:MG_.NB+n[3], MG_.NB+1:MG_.NB+n[2], MG_.NB+1:MG_.NB+n[1]]) : M2GSP.get_ta(ms.u[L+1], sl[L])
    d = Us .- Ud
    @printf("L%d  max|u_d| %.3e  rel rms diff %.3e  max diff %.3e  NaN %d\n", L, maximum(abs, Ud), sqrt(sum(abs2, d) / sum(abs2, Ud)), maximum(abs, d), count(isnan, Us))
end
