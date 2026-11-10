# T2a / WP-G step 4: targets from the z = 0 parent snapshot: FoF (b = 0.2), the 10 most massive halos separated by
# > 30 h^-1 Mpc, plus 5 random Lagrangian points (R_L = 4).  Writes WG/targets.h5 and WG/targets.md.
# usage: julia -t 32 --project=<env> targets.jl
using HDF5, Printf, Random, Statistics, Dates
include(joinpath(@__DIR__, "common.jl")); include(joinpath(@__DIR__, "fof.jl")); include(joinpath(@__DIR__, "metrics.jl"))
const OMEGA_M = 0.3099
const RHO_CRIT = 2.77536627e11         # h^2 Msun / Mpc^3
const MP = RHO_CRIT * OMEGA_M * (L_BOX / NP)^3     # particle mass, Msun/h
const T_TAPER = 4 * H_MESH

snap(z) = h5open(f -> (read(f["pos"]), read(f["mom"])), joinpath(WG, "parent", @sprintf("snap_z%.1f.h5", z)), "r")
lattice_q(e) = ((mod(e - 1, NP)) + 0.5) * H_MESH, ((div(e - 1, NP) % NP) + 0.5) * H_MESH, ((div(e - 1, NP^2)) + 0.5) * H_MESH

function lagr_radii(qc)        # Lagrangian distance s of every lattice site to qc (minimum image)
    s = Vector{Float64}(undef, NP^3)
    Threads.@threads for k in 1:NP
        for j in 1:NP, i in 1:NP
            e = i + NP * (j - 1) + NP^2 * (k - 1)
            dx = minimg((i - 0.5) * H_MESH - qc[1], L_BOX); dy = minimg((j - 0.5) * H_MESH - qc[2], L_BOX); dz = minimg((k - 0.5) * H_MESH - qc[3], L_BOX)
            s[e] = sqrt(dx * dx + dy * dy + dz * dz)
        end
    end
    return s
end
qmat(ids) = hcat([collect(lattice_q(e)) for e in ids]...)

"R_Delta: outermost particle distance r_k (k >= 10, particles sorted by distance) with mean overdensity (units of the mean) >= Delta."
function r_delta(posall, c, Delta; rmax = 40.0)
    r = Float64[]
    for j in axes(posall, 2)
        dx = minimg(posall[1, j] - c[1], L_BOX); abs(dx) > rmax && continue
        dy = minimg(posall[2, j] - c[2], L_BOX); abs(dy) > rmax && continue
        dz = minimg(posall[3, j] - c[3], L_BOX)
        d = sqrt(dx * dx + dy * dy + dz * dz); d < rmax && push!(r, d)
    end
    sort!(r); R = NaN
    for k in 10:length(r)
        Delta_k = k * H_MESH^3 / (4π / 3 * r[k]^3)
        Delta_k >= Delta && (R = r[k])
    end
    return R
end

pos0, _ = snap(0.0)
t = @elapsed (halos, npairs) = fof_halos(pos0, L_BOX, NP; b = 0.2, minnp = 32)
@printf "FoF z=0: %d halos with >=32 particles (%.1f s); largest %d\n" length(halos) t length(halos[1])
posz = Dict(0.0 => pos0)
for z in (1.0, 0.5); posz[z] = snap(z)[1]; end

# --- cluster candidates in mass order; select with 30 Mpc/h separation (shrinking-sphere centres at z = 0)
sel = Int[]; cen0 = Vector{Vector{Float64}}()
for (ih, hlo) in enumerate(halos)
    c = shrinking_sphere(Float64.(pos0[:, hlo]), L_BOX)
    if all(sqrt(sum(abs2, minimg.(c .- c2, L_BOX))) > 30.0 for c2 in cen0)
        push!(sel, ih); push!(cen0, c)
    end
    length(sel) == 10 && break
end
@printf "selected halos (rank in FoF mass list): %s\n" string(sel)

struct Tgt
    name::String; kind::Symbol; ids::Vector{Int32}; q_c::Vector{Float64}; R_L::Float64; mass_msun::Float64; npart::Int
    centres::Dict{Float64,Vector{Float64}}; R200c::Float64; R200m::Float64; com0::Vector{Float64}
end
tgts = Tgt[]
function qcentre(ids)      # Lagrangian centre: periodic mean of the lattice positions
    Q = Float64.(qmat(ids)); ref = Q[:, 1]
    c = ref
    for _ in 1:3; c = c .+ vec(mean(minimg_vec(Q, c, L_BOX); dims = 2)); end
    return mod.(c, L_BOX), Q
end
for (n, ih) in enumerate(sel)
    ids = halos[ih]
    qc, Q = qcentre(ids)
    rq = sort(vec(sqrt.(sum(abs2, minimg_vec(Q, qc, L_BOX); dims = 1))))
    R_L = quantile(rq, 0.9)
    cz = Dict(z => shrinking_sphere(Float64.(posz[z][:, ids]), L_BOX) for z in OUT_Z)
    com0 = mod.(com_unwrapped(Float64.(pos0[:, ids]), cz[0.0], L_BOX), L_BOX)
    R200c = r_delta(pos0, cz[0.0], 200 / OMEGA_M); R200m = r_delta(pos0, cz[0.0], 200.0)
    push!(tgts, Tgt(@sprintf("halo%02d", n), :halo, Int32.(ids), qc, R_L, length(ids) * MP, length(ids), cz, R200c, R200m, com0))
end
rng = MersenneTwister(20261110 + 7)
for n in 1:5
    qc = L_BOX .* rand(rng, 3)
    s = lagr_radii(qc); ids = findall(<(4.0), s)
    cz = Dict(z => shrinking_sphere(Float64.(posz[z][:, ids]), L_BOX) for z in OUT_Z)
    com0 = mod.(com_unwrapped(Float64.(pos0[:, ids]), cz[0.0], L_BOX), L_BOX)
    push!(tgts, Tgt(@sprintf("rand%02d", n), :random, Int32.(ids), qc, 4.0, length(ids) * MP, length(ids), cz, NaN, NaN, com0))
end

# --- per-B zone numbers and HDF5 / markdown
md = IOBuffer()
println(md, "| target | N_FoF | M [1e14 Msun/h] | R_L | R_200c | R_200m | q_c (x,y,z) | centre z=0 (x,y,z) | s.t. N_m(N) B=5/10/15 | R_N (B=5,10,15) | R_S (B=5,10,15) | R_S+t/2 max | < 0.4L ? |")
println(md, "|---|---|---|---|---|---|---|---|---|---|---|---|---|")
h5open(joinpath(WG, "targets.h5"), "w") do h
    a = attrs(h)
    a["description"] = "T2a targets (WP-G). Per target: ids (1-based lattice index e=i+N(j-1)+N^2(k-1), the z=0 FoF members, or Lagrangian sites s<R_L for random points), q_c (min-image Lagrangian centre, [0,L)), R_L (90th percentile of |q-q_c| of ids; =4 for random points), shrinking-sphere centres of ids at z=1,0.5,0 (full id set), R200c/R200m at z=0 (NaN for random), per-B zone sizes."
    a["L"] = L_BOX; a["N"] = NP; a["h_mesh"] = H_MESH; a["particle_mass_Msun_h"] = MP; a["Omega_m"] = OMEGA_M
    a["fof_b"] = 0.2; a["fof_minnp"] = 32; a["n_fof_halos"] = length(halos); a["created"] = string(now())
    a["fof_ranks_selected"] = sel
    a["R200"] = "R200c: outermost r_k (k>=10) with mean enclosed density >= 200 rho_crit = 200/Omega_m rho_mean; R200m: >= 200 rho_mean; particles of the full z=0 snapshot around the shrinking-sphere centre"
    a["shrinking_sphere"] = "shrink 0.95, stop below max(10, 10% N) particles"
    for t in tgts
        g = create_group(h, t.name)
        g["ids"] = t.ids; g["q_c"] = t.q_c
        ga = attrs(g)
        ga["kind"] = String(t.kind); ga["R_L"] = t.R_L; ga["mass_Msun_h"] = t.mass_msun; ga["npart"] = t.npart
        ga["R200c"] = t.R200c; ga["R200m"] = t.R200m
        g["centre_z1.0"] = t.centres[1.0]; g["centre_z0.5"] = t.centres[0.5]; g["centre_z0.0"] = t.centres[0.0]
        g["com_z0.0"] = t.com0
        s = lagr_radii(t.q_c)
        idsmask = falses(NP^3); idsmask[t.ids] .= true
        nN = Int[]; nm = Int[]; RNs = Float64[]; RSs = Float64[]
        for B in BS
            RN = t.R_L + B; w = 0.64 * RN; RS = RN + w
            push!(RNs, RN); push!(RSs, RS)
            inN = s .< RN
            push!(nN, count(inN)); push!(nm, count(inN .& idsmask))
            gb = create_group(g, @sprintf("B%02d", B))
            gb["ids_in_N"] = Int32.(findall(inN .& idsmask))
            gba = attrs(gb)
            gba["R_N"] = RN; gba["w"] = w; gba["R_S"] = RS; gba["R_S_plus_t2"] = RS + T_TAPER / 2
            gba["n_zoneN"] = count(inN); gba["n_ids_in_N"] = count(inN .& idsmask); gba["t"] = T_TAPER
            gba["RS_plus_t2_lt_0.4L"] = Int(RS + T_TAPER / 2 < 0.4 * L_BOX)
            gba["overlaps_periodic_image"] = Int(2 * (RS + T_TAPER / 2) > L_BOX)
        end
        @printf(md, "| %s | %d | %.2f | %.2f | %.2f | %.2f | (%.1f, %.1f, %.1f) | (%.1f, %.1f, %.1f) | %d/%d/%d (of %d) | %.1f, %.1f, %.1f | %.1f, %.1f, %.1f | %.1f | %s |\n",
                t.name, t.npart, t.mass_msun / 1e14, t.R_L, t.R200c, t.R200m, t.q_c..., t.centres[0.0]..., nm..., t.npart, RNs..., RSs...,
                RSs[end] + T_TAPER / 2, all(RSs .+ T_TAPER / 2 .< 0.4 * L_BOX) ? "yes" : "NO")
        @printf "%s done: N=%d R_L=%.2f R200c=%.2f R200m=%.2f; N in zone N (B=5,10,15) = %s\n" t.name t.npart t.R_L t.R200c t.R200m string(nN)
    end
end
write(joinpath(WG, "targets.md"), String(take!(md)))
println("wrote targets.h5 / targets.md")
