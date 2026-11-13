# P10 hybrid side: target/tier definitions and IC accessors for the 1024^3 parent (reads the raw S/P files through mmap; nothing O(N^3) is held in memory).
include(joinpath(@__DIR__, "common10.jl"))
using DelimitedFiles, Mmap
import ZoomLPT
const TARGET = get(ENV, "P10_TARGET", "T001"); const ZEND = parse(Float64, get(ENV, "P10_ZEND", "20")); const TAU = 0.4
const HTOP_CELLS = parse(Float64, get(ENV, "P10_HTOP", "4"))
const HD = joinpath(WL, "hybrid_" * TARGET * get(ENV, "P10_HD_TAG", "")); const ICDIR = joinpath(HD, "ics"); const RDIR = joinpath(HD, "runs"); const ADIR = joinpath(HD, "analysis")
for d in (HD, ICDIR, RDIR, ADIR); mkpath(d); end
const TABLE_H = parse(Float64, get(ENV, "P10_TABLE_H", "4"))      # h_top the table was generated for (taper t = 4 TABLE_H cells)
const TABLE = joinpath(WL, "tables", @sprintf("%s_z%.0f_h%g%s.h5", TARGET, ZEND, TABLE_H, get(ENV, "P10_TABLE_TAG", "")))
const HD_TAG = get(ENV, "P10_HD_TAG", "")
function target_rows()
    d, hd = readdlm(joinpath(WL, "rtau.csv"), ','; header = true); ci(nm) = findfirst(==(nm), vec(hd))
    row = first(i for i in axes(d, 1) if String(d[i, ci("target")]) == TARGET && Float64(d[i, ci("z_end")]) == ZEND && Float64(d[i, ci("tau")]) == TAU)
    return (; RT_cells = Float64(d[row, ci("r_tau_cells")]), RL_cells = Float64(d[row, ci("R_L_cells")]), Np = Int(d[row, ci("Np")]))
end
const TR = target_rows()
const RT = parse(Float64, get(ENV, "P10_RT_CELLS", string(TR.RT_cells))) * H_MESH      # P10_RT_CELLS: R_T override (Part B-prime: R_T > r_tau is allowed, LPT is better beyond r_tau)
const RF_CELLS = parse(Float64, get(ENV, "P10_RF", string(max(60.0, ceil(2.6 * TR.RL_cells)))))
const RF = RF_CELLS * H_MESH
const VARIANTS = Dict("H1" => [1], "H2" => [1, 4], "H3" => [1, 2, 4], "H5" => [1, 2, 4, 8, 16], "H2b" => [1, 16])
variant_radii(name) = name == "H1" ? [RT] : (J = length(VARIANTS[name]); name in ("H2", "H2b") ? [RF, RT] : ZoomLPT.tier_radii(; R_f = RF, R_T = RT, dx_f = H_MESH, n_tiers = J))
minimg1(d) = d - L_BOX * round(d / L_BOX)
lattice_ijk(e) = ((e - 1) % NP, ((e - 1) ÷ NP) % NP, (e - 1) ÷ NP^2)
lattice_e(i, j, k) = (mod(i, NP) + 1) + NP * mod(j, NP) + NP^2 * mod(k, NP)
function s_of(q, qc)
    r2 = 0.0
    for c in 1:3
        d = q[c] - qc[c]; n = -round(Int, d / L_BOX)
        r2 += (q[c] + n * L_BOX - qc[c])^2
    end
    return sqrt(r2)
end
sfun_of(qc) = (i, j, k) -> s_of(((i + 0.5) * H_MESH, (j + 0.5) * H_MESH, (k + 0.5) * H_MESH), qc)
cfun_of(qc) = (x, y, z) -> s_of((x * H_MESH, y * H_MESH, z * H_MESH), qc)
# ICs through mmap: x(c, e) = (lattice centre + s h) (unwrapped, NOT wrapped), p(c, e)
struct ICView{T}; S::Matrix{Float32}; kind::Symbol; end
ic_S() = Mmap.mmap(joinpath(WL, "ics", "S.f32"), Matrix{Float32}, (3, NP^3))
ic_P() = Mmap.mmap(joinpath(WL, "ics", "P.f32"), Matrix{Float32}, (3, NP^3))
function xpar(S, c, e)
    i, j, k = lattice_ijk(e)
    return ((c == 1 ? i : c == 2 ? j : k) + 0.5) * H_MESH + Float64(S[c, e]) * H_MESH
end
function make_particles(blocks, S, P, qc)
    n = length(blocks)
    x = zeros(3, n); p = zeros(3, n); V = zeros(n); size_ = Int8[b[1] for b in blocks]; lid = zeros(Int32, n); q = zeros(3, n)
    Threads.@threads for j in 1:n
        (b, I0, J0, K0) = blocks[j]
        e1 = lattice_e(I0, J0, K0)
        xr = (xpar(S, 1, e1), xpar(S, 2, e1), xpar(S, 3, e1))
        Vs = 0.0; xs = zeros(3); ps = zeros(3); qs = zeros(3)
        for k in 0:b-1, jj in 0:b-1, i in 0:b-1
            e = lattice_e(I0 + i, J0 + jj, K0 + k); w = H_MESH^3; Vs += w
            ql = ((I0 + i + 0.5) * H_MESH, (J0 + jj + 0.5) * H_MESH, (K0 + k + 0.5) * H_MESH)
            for c in 1:3
                xs[c] += w * minimg1(xpar(S, c, e) - xr[c]); ps[c] += w * Float64(P[c, e]); qs[c] += w * ql[c]
            end
        end
        xm = [xr[c] + xs[c] / Vs for c in 1:3]
        x[:, j] = [qc[c] + minimg1(xm[c] - qc[c]) for c in 1:3]
        p[:, j] = ps ./ Vs; V[j] = Vs; q[:, j] = qs ./ Vs
        b == 1 && (lid[j] = e1)
    end
    return (; x, p, V, size = size_, lid, q)
end
function conservation(part, blocks, S, P)
    mV_par = 0.0; pV_par = zeros(3); dm_par = zeros(3); pabs = 0.0; dabs = 0.0
    for (b, I0, J0, K0) in blocks, k in 0:b-1, j in 0:b-1, i in 0:b-1
        e = lattice_e(I0 + i, J0 + j, K0 + k); w = H_MESH^3; mV_par += w
        ql = ((I0 + i + 0.5) * H_MESH, (J0 + j + 0.5) * H_MESH, (K0 + k + 0.5) * H_MESH)
        for c in 1:3
            pV_par[c] += w * P[c, e]; dm_par[c] += w * minimg1(xpar(S, c, e) - ql[c])
        end
        pabs += w * sqrt(sum(c -> Float64(P[c, e])^2, 1:3)); dabs += w * sqrt(sum(c -> minimg1(xpar(S, c, e) - ql[c])^2, 1:3))
    end
    mV = sum(part.V); pV = zeros(3); dm = zeros(3)
    for j in eachindex(part.V), c in 1:3
        pV[c] += part.V[j] * part.p[c, j]; dm[c] += part.V[j] * minimg1(part.x[c, j] - part.q[c, j])
    end
    return (; mass = abs(mV - mV_par) / mV_par, mom = maximum(abs.(pV .- pV_par)) / pabs, dmoment = maximum(abs.(dm .- dm_par)) / dabs)
end
