# WP-N (T6 hybrid zoom / T5 environment): common definitions.  Reads WG/WH/WJ/WM read-only; writes only under WN.
include(joinpath(@__DIR__, "..", "t2a", "common.jl"))      # WG, L_BOX, NP, H_MESH, step_list(), BS, KC, NFILT, LMAX, NT, OUT_Z ...
using Dates
const WH = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpH"
const WJ = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpJ"
const WM = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpM"
const WN = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpN"
const NDIR = joinpath(WH, "ics_N")                 # zone-N (B = 5/10/15) particle subsets of the parent ICs
const ICDIR = joinpath(WN, "ics"); const TDIR = joinpath(WN, "tables"); const RDIR = joinpath(WN, "runs"); const ADIR = joinpath(WN, "analysis")
for d in (ICDIR, TDIR, RDIR, ADIR, joinpath(WN, "logs")); mkpath(d); end
const OMEGA_M = 0.3099
const HALOS = ["halo01", "halo02", "halo03"]
const BFINE = 10.0
const RT_FACS = [1.5, 2.0, 3.0]
const CONV_FAC = 2.0              # the conv-merge layout (R_2 = R_N + 0.5 (R_T - R_N)) is the one of R_T = CONV_FAC R_N, extended over the whole box
say(msg) = (println("[", Dates.format(Dates.now(), "HH:MM:SS"), "] ", msg); flush(stdout))
rtname(f) = @sprintf("RT%03d", round(Int, 100f))
minimg1(d) = d - L_BOX * round(d / L_BOX)
lattice_ijk(e) = ((e - 1) % NP, ((e - 1) ÷ NP) % NP, (e - 1) ÷ NP^2)          # 0-based
lattice_e(i, j, k) = (mod(i, NP) + 1) + NP * mod(j, NP) + NP^2 * mod(k, NP)       # 0-based wrapped i,j,k
lattice_q(e) = let (i, j, k) = lattice_ijk(e); ((i + 0.5) * H_MESH, (j + 0.5) * H_MESH, (k + 0.5) * H_MESH) end

"Lagrangian distance of a (possibly non-lattice) point q to q_c, with the SAME arithmetic as ZoomLPT.zone_split (unwrap about q_c, then Euclid)."
function s_of(q, qc)
    r2 = 0.0
    for c in 1:3
        d = q[c] - qc[c]; n = -round(Int, d / L_BOX)
        r2 += (q[c] + n * L_BOX - qc[c])^2
    end
    return sqrt(r2)
end
"s of all lattice points (zone_split arithmetic)."
function lattice_s(qc)
    s = Vector{Float64}(undef, NP^3)
    Threads.@threads for e in 1:NP^3
        s[e] = s_of(lattice_q(e), qc)
    end
    return s
end

"""
    build_blocks(s, qc, R_N, R_2, R_T) -> (blocks, stats)

Merged-level layout on the parent lattice (aligned 4^3 / 2^3 blocks, indices 0-based).  `s` = Lagrangian radii of the lattice points.
Zone N = points with s < R_N (single, level 8).  Points with R_N <= s < R_T are covered by blocks:
  1. every aligned 4^3 block is a LEVEL-6 block iff its centre has s >= R_2 AND all its 64 points lie in [R_N, R_T);
  2. otherwise it is split into its eight aligned 2^3 sub-blocks; a sub-block is a LEVEL-7 block iff its centre has s >= R_N AND all 8 points lie in [R_N, R_T);
  3. otherwise (block STRADDLES R_N or R_T) its points with s < R_T become single level-8 particles.
So the particle set tiles EXACTLY {s < R_T}, the table's zone S starts at s >= R_T (no overlap, no gap), and fine particles are never merged.
Level-6 blocks whose 2^3 children are cleaner than the parent are counted as 'demoted'.  Returns blocks as (level, I0, J0, K0).
"""
function build_blocks(s, qc, R_N, R_2, R_T)
    blocks = NTuple{4,Int}[]
    nb = NP ÷ 4
    st = Dict(:l6 => 0, :l7 => 0, :l7_in_dem4 => 0, :single_inside => 0, :single_skin => 0, :straddle4 => 0)
    inrange(e) = s[e] >= R_N && s[e] < R_T
    for K in 0:nb-1, J in 0:nb-1, I in 0:nb-1
        I0, J0, K0 = 4I, 4J, 4K
        # quick reject: whole 4^3 block beyond R_T (all points s >= R_T) -> nothing; cheap bound via the centre
        sc = s_of(((I0 + 2) * H_MESH, (J0 + 2) * H_MESH, (K0 + 2) * H_MESH), qc)
        sc > R_T + 4 * sqrt(3) * H_MESH && continue
        clean4 = true; any_in = false
        for k in 0:3, j in 0:3, i in 0:3
            e = lattice_e(I0 + i, J0 + j, K0 + k)
            inrange(e) ? (any_in = true) : (clean4 = false)
        end
        if clean4 && sc >= R_2
            push!(blocks, (6, I0, J0, K0)); st[:l6] += 1; continue
        end
        clean4 || (st[:straddle4] += any_in ? 1 : 0)
        for k2 in 0:1, j2 in 0:1, i2 in 0:1
            a, b, c = I0 + 2i2, J0 + 2j2, K0 + 2k2
            sc2 = s_of(((a + 1) * H_MESH, (b + 1) * H_MESH, (c + 1) * H_MESH), qc)
            clean2 = true
            for k in 0:1, j in 0:1, i in 0:1
                inrange(lattice_e(a + i, b + j, c + k)) || (clean2 = false)
            end
            if clean2 && sc2 >= R_N
                push!(blocks, (7, a, b, c)); st[:l7] += 1; clean4 && (st[:l7_in_dem4] += 1)
            else
                for k in 0:1, j in 0:1, i in 0:1
                    e = lattice_e(a + i, b + j, c + k)
                    s[e] < R_T || continue
                    push!(blocks, (8, a + i, b + j, c + k)); s[e] < R_N ? (st[:single_inside] += 1) : (st[:single_skin] += 1)
                end
            end
        end
    end
    return blocks, st
end

"""
    make_particles(blocks, x_par, p_par, V_par, qc) -> NamedTuple(x, p, V, level, lid, cell, q)

Merge: V = ΣV_i, x = COM (minimum-image about the first member, then unwrapped about q_c), p = ΣV_i p_i / V.  `q` = the block's Lagrangian centre
(centre of mass of its lattice points; equal weights), `lid` = lattice index for single particles else 0.
"""
function make_particles(blocks, x_par, p_par, V_par, qc)
    n = length(blocks)
    x = zeros(3, n); p = zeros(3, n); V = zeros(n); level = Int8[b[1] for b in blocks]; lid = zeros(Int32, n); q = zeros(3, n); npts = zeros(Int32, n)
    for (j, (lev, I0, J0, K0)) in enumerate(blocks)
        s = lev == 8 ? 1 : lev == 7 ? 2 : 4
        e1 = lattice_e(I0, J0, K0)
        xr = (x_par[1, e1], x_par[2, e1], x_par[3, e1])
        Vs = 0.0; xs = zeros(3); ps = zeros(3); qs = zeros(3)
        for k in 0:s-1, jj in 0:s-1, i in 0:s-1
            e = lattice_e(I0 + i, J0 + jj, K0 + k); w = V_par[e]; Vs += w
            ql = ((I0 + i + 0.5) * H_MESH, (J0 + jj + 0.5) * H_MESH, (K0 + k + 0.5) * H_MESH)
            for c in 1:3
                xs[c] += w * minimg1(x_par[c, e] - xr[c]); ps[c] += w * p_par[c, e]; qs[c] += w * ql[c]
            end
        end
        xm = [xr[c] + xs[c] / Vs for c in 1:3]
        x[:, j] = [qc[c] + minimg1(xm[c] - qc[c]) for c in 1:3]      # unwrapped about q_c
        p[:, j] = ps ./ Vs; V[j] = Vs; q[:, j] = qs ./ Vs; npts[j] = s^3
        lev == 8 && (lid[j] = e1)
    end
    return (; x, p, V, level, lid, q, npts)
end

"Conservation tests of a merged particle set against the lattice points it covers.  Returns relative errors."
function conservation(part, blocks, x_par, p_par, V_par)
    mV = 0.0; pV = zeros(3); dm = zeros(3); mV_par = 0.0; pV_par = zeros(3); dm_par = zeros(3); pabs = 0.0; dabs = 0.0
    for (lev, I0, J0, K0) in blocks
        s = lev == 8 ? 1 : lev == 7 ? 2 : 4
        for k in 0:s-1, j in 0:s-1, i in 0:s-1
            e = lattice_e(I0 + i, J0 + j, K0 + k); w = V_par[e]; mV_par += w
            ql = ((I0 + i + 0.5) * H_MESH, (J0 + j + 0.5) * H_MESH, (K0 + k + 0.5) * H_MESH)
            for c in 1:3
                pV_par[c] += w * p_par[c, e]; dm_par[c] += w * minimg1(x_par[c, e] - ql[c])
            end
            pabs += w * sqrt(sum(abs2, view(p_par, :, e))); dabs += w * sqrt(sum(c -> minimg1(x_par[c, e] - ql[c])^2, 1:3))
        end
    end
    for j in eachindex(part.V)
        mV += part.V[j]
        for c in 1:3
            pV[c] += part.V[j] * part.p[c, j]; dm[c] += part.V[j] * minimg1(part.x[c, j] - part.q[c, j])
        end
    end
    return (; mass = abs(mV - mV_par) / mV_par, mom = maximum(abs.(pV .- pV_par)) / pabs, dmoment = maximum(abs.(dm .- dm_par)) / dabs, mV, mV_par)
end
