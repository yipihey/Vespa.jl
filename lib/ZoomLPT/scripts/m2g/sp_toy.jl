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
function fint0(L)
    n = geos[L].n; o = L == lmin ? (0, 0, 0) : absoff[L]
    A = zeros(n[3], n[2], n[1]); for i in 1:n[1], j in 1:n[2], k in 1:n[3]
        A[k, j, i] = fa((o[1] + i - 0.5) / 2^L, (o[2] + j - 0.5) / 2^L, (o[3] + k - 0.5) / 2^L)
    end
    if get(ENV, "TOY_ROUGH", "0") == "1"       # white noise in absolute cell coordinates (coarse = 2x2x2 mean of fine is NOT imposed; MG tolerates inconsistent f)
        for i in 1:n[1], j in 1:n[2], k in 1:n[3]
            h = hash((L, o[1] + i, o[2] + j, o[3] + k)); A[k, j, i] += 0.3 * ((h % 20001) / 10000 - 1)
        end
        A .-= sum(A) / length(A)
    end; A
end
FCONS = Dict{Int,Array{Float64,3}}(L => fint0(L) for L in lmin:lmax)
if get(ENV, "TOY_CONS", "1") == "1"
    for L in lmax-1:-1:lmin
        g = geos[L+1]; n = g.n; ox, oy, oz = g.off; A = FCONS[L]; Fv = FCONS[L+1]
        for i in 0:n[1]÷2-1, j in 0:n[2]÷2-1, k in 0:n[3]÷2-1
            A[k+oz+1, j+oy+1, i+ox+1] = sum(Fv[2k+dk+1, 2j+dj+1, 2i+di+1] for di in 0:1, dj in 0:1, dk in 0:1) / 8
        end
    end
end
fint(L) = FCONS[L]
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

# ---- mask-shaped sets (tiles of a central region + coarsened finer set, dilated by one tile): convergence + difference to the dense solution
include(joinpath(@__DIR__, "sp_geom.jl"))
Bm = parse(Int, get(ENV, "TOY_BM", "8")); Hm = parse(Int, get(ENV, "TOY_H", "8"))
cellsfn(L) = (n = geos[L].n; lo = ntuple(a -> n[a] ÷ 2 - 4, 3); hi = ntuple(a -> n[a] ÷ 2 + 4, 3); hcat([[i, j, k] for i in lo[1]:hi[1], j in lo[2]:hi[2], k in lo[3]:hi[3]]...))
Dm = mask_tiles(cellsfn, geos, 6, lmax, Bm, Hm)
slm = Dict(L => M2GSP.make_slev(geos[L].n, Bm, Dm[L]) for L in 6:lmax)
for L in 6:lmax; @printf("L%d tiles %d of %d\n", L, length(slm[L].it), prod(cld.(geos[L].n, Bm))); end
mm = M2GSP.make_mgs(be, T, lmin, lmax, geos, slm)
MG_.set_f!(mm, lmin, T.(fint(lmin)))
for L in 6:lmax; M2GSP.set_ta!(mm.f[L+1], slm[L], T.(fint(L))); end
ENV["M2G_PSIL"] = "1"; ENV["M2G_FORCE"] = "7,7,7"; M2GSP.MG.FORCE_CALLS[] = 2; (get(ENV, "TOY_GS", "wave") == "tile" && (M2GSP.GSMODE[] = :tile))
M2GSP.solve_sp!(mm; tag="mask")
for L in lmin:lmax
    n = geos[L].n
    Ud = Float64.(Array(mg.u[L+1])[MG_.NB+1:MG_.NB+n[3], MG_.NB+1:MG_.NB+n[2], MG_.NB+1:MG_.NB+n[1]])
    Us = L == lmin ? Float64.(Array(mm.u[L+1])[MG_.NB+1:MG_.NB+n[3], MG_.NB+1:MG_.NB+n[2], MG_.NB+1:MG_.NB+n[1]]) : M2GSP.get_ta(mm.u[L+1], slm[L])
    msk = .!isnan.(Us); d = (Us .- Ud)[msk]
    @printf("mask L%d  cells %d  rel rms diff %.3e  max %.3e\n", L, count(msk), sqrt(sum(abs2, d) / sum(abs2, Ud[msk])), maximum(abs, d))
end

# ---- mixed precision on the mask-shaped hierarchy
println("---- mixed precision, mask")
mmx = M2GSP.make_mgs(be, Float64, lmin, lmax, geos, slm; role=:f64)
m32 = M2GSP.make_mgs(be, Float32, lmin, lmax, geos, slm; role=:f32)
MG_.set_f!(mmx, lmin, fint(lmin))
for L in 6:lmax; M2GSP.set_ta!(mmx.f[L+1], slm[L], fint(L)); end
ENV["M2G_FORCE"] = "7,7,7,7"; M2GSP.MG.FORCE_CALLS[] = 3
M2GSP.solve_mixed_sp!(mmx, m32; tag="mixed")
for L in lmin:lmax
    n = geos[L].n
    Ua = L == lmin ? Float64.(Array(mm.u[L+1])[MG_.NB+1:MG_.NB+n[3], MG_.NB+1:MG_.NB+n[2], MG_.NB+1:MG_.NB+n[1]]) : M2GSP.get_ta(mm.u[L+1], slm[L])
    Ub = L == lmin ? Float64.(Array(mmx.u[L+1])[MG_.NB+1:MG_.NB+n[3], MG_.NB+1:MG_.NB+n[2], MG_.NB+1:MG_.NB+n[1]]) : M2GSP.get_ta(mmx.u[L+1], slm[L])
    msk = .!isnan.(Ua); d = (Ub .- Ua)[msk]
    @printf("mixed vs plain mask L%d  rel rms diff %.3e\n", L, sqrt(sum(abs2, d) / sum(abs2, Ua[msk])))
end
