# P9 validation (T4 periodic parent B1, many-level merged-lattice hybrids): common definitions.  Reads wpL/wpM read-only; writes only under P9.
include(joinpath(@__DIR__, "..", "t4", "common.jl"))          # WL, L_BOX, NP, H_MESH, OMEGA_M, OUT_Z, step_list(), RHO_CRIT, HLITTLE, say
using DelimitedFiles
import ZoomLPT
const WM = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpM"
const P9 = "/zpool/nvme/data/tabel_scratch/deepzoom/p9"
const ICDIR = joinpath(P9, "ics"); const RDIR = joinpath(P9, "runs"); const ADIR = joinpath(P9, "analysis")
for d in (ICDIR, RDIR, ADIR, joinpath(P9, "logs")); mkpath(d); end
const TARGET = "B1"; const TAU = 0.4
const TABLE = joinpath(WM, "t4", "tables", "B1_tau0.4.h5")
const RF_CELLS = parse(Float64, get(ENV, "P9_RF", "10")); const RF = RF_CELLS * H_MESH      # frozen run: 10 cells; P9_RF=14,18 are the labelled post-hoc fine-radius scans
const TAG = RF_CELLS == 10.0 ? "" : @sprintf("_rf%02d", round(Int, RF_CELLS))
# variants: name -> block sizes (tier merges); radii from ZoomLPT.tier_radii (geometric R_f -> R_T with J = length(sizes) tiers)
const VARIANTS = Dict("H1" => [1], "H2" => [1, 4], "H3" => [1, 2, 4], "H4" => [1, 2, 4, 8])
function load_rt()
    d, hd = readdlm(joinpath(WL, "rtau.csv"), ','; header = true)
    ci(nm) = findfirst(==(nm), vec(hd))
    for i in axes(d, 1)
        (String(d[i, ci("target")]) == TARGET && Float64(d[i, ci("tau")]) == TAU) && return Float64(d[i, ci("r_tau")])
    end
    error("no r_tau")
end
"tier outer radii of a variant (H2: [R_f, R_T]; Hn: geometric)"
variant_radii(name, RT) = name == "H1" ? [RT] : (J = length(VARIANTS[name]); name == "H2" ? [RF, RT] : ZoomLPT.tier_radii(; R_f = RF, R_T = RT, dx_f = H_MESH, n_tiers = J))

minimg1(d) = d - L_BOX * round(d / L_BOX)
lattice_ijk(e) = ((e - 1) % NP, ((e - 1) ÷ NP) % NP, (e - 1) ÷ NP^2)
lattice_e(i, j, k) = (mod(i, NP) + 1) + NP * mod(j, NP) + NP^2 * mod(k, NP)
"Lagrangian distance of a point (physical coordinates) to q_c, minimum image per axis, same arithmetic as ZoomLPT.zone_split."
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

"Merge blocks (size b, corner I0,J0,K0) into particles: V = ΣV_i, x = COM (min-image about the first member, unwrapped about q_c), p = ΣV_i p_i/V."
function make_particles(blocks, x_par, p_par, V_par, qc)
    n = length(blocks)
    x = zeros(3, n); p = zeros(3, n); V = zeros(n); size_ = Int8[b[1] for b in blocks]; lid = zeros(Int32, n); q = zeros(3, n)
    Threads.@threads for j in 1:n
        (b, I0, J0, K0) = blocks[j]
        e1 = lattice_e(I0, J0, K0)
        xr = (Float64(x_par[1, e1]), Float64(x_par[2, e1]), Float64(x_par[3, e1]))
        Vs = 0.0; xs = zeros(3); ps = zeros(3); qs = zeros(3)
        for k in 0:b-1, jj in 0:b-1, i in 0:b-1
            e = lattice_e(I0 + i, J0 + jj, K0 + k); w = Float64(V_par[e]); Vs += w
            ql = ((I0 + i + 0.5) * H_MESH, (J0 + jj + 0.5) * H_MESH, (K0 + k + 0.5) * H_MESH)
            for c in 1:3
                xs[c] += w * minimg1(x_par[c, e] - xr[c]); ps[c] += w * p_par[c, e]; qs[c] += w * ql[c]
            end
        end
        xm = [xr[c] + xs[c] / Vs for c in 1:3]
        x[:, j] = [qc[c] + minimg1(xm[c] - qc[c]) for c in 1:3]
        p[:, j] = ps ./ Vs; V[j] = Vs; q[:, j] = qs ./ Vs
        b == 1 && (lid[j] = e1)
    end
    return (; x, p, V, size = size_, lid, q)
end

"Conservation of mass, momentum and the displacement moment against the lattice points covered."
function conservation(part, blocks, x_par, p_par, V_par)
    mV_par = 0.0; pV_par = zeros(3); dm_par = zeros(3); pabs = 0.0; dabs = 0.0
    for (b, I0, J0, K0) in blocks, k in 0:b-1, j in 0:b-1, i in 0:b-1
        e = lattice_e(I0 + i, J0 + j, K0 + k); w = Float64(V_par[e]); mV_par += w
        ql = ((I0 + i + 0.5) * H_MESH, (J0 + j + 0.5) * H_MESH, (K0 + k + 0.5) * H_MESH)
        for c in 1:3
            pV_par[c] += w * p_par[c, e]; dm_par[c] += w * minimg1(x_par[c, e] - ql[c])
        end
        pabs += w * sqrt(sum(abs2, view(p_par, :, e))); dabs += w * sqrt(sum(c -> minimg1(x_par[c, e] - ql[c])^2, 1:3))
    end
    mV = sum(part.V); pV = zeros(3); dm = zeros(3)
    for j in eachindex(part.V), c in 1:3
        pV[c] += part.V[j] * part.p[c, j]; dm[c] += part.V[j] * minimg1(part.x[c, j] - part.q[c, j])
    end
    return (; mass = abs(mV - mV_par) / mV_par, mom = maximum(abs.(pV .- pV_par)) / pabs, dmoment = maximum(abs.(dm .- dm_par)) / dabs)
end
