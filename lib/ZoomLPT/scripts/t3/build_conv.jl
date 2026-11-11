# T3 conv-MUSIC step 2 + conv-merge: from the MUSIC2 arepo output of one halo build
#   WJ/ics/conv_music_<halo>.h5   (MUSIC particles in OUR units: un-shifted, comoving h^-1 Mpc, p = a^2 dx/dt with H0 = 1, volume weights V_j)
#   WJ/ics/conv_merge_<halo>.h5   (same level layout, every particle built from the parent ICs: level 8 unchanged, level 7 = 2^3, level 6 = 4^3 merges)
# and reports the level-8 initial mismatch (MUSIC vs parent ICs, same Lagrangian points) and the conservation tests of the merge.
# usage: julia -t 8 --project=<WJ/env_music or the gpu env> lib/ZoomLPT/scripts/t3/build_conv.jl halo01
using HDF5, Printf, Statistics
include(joinpath(@__DIR__, "common.jl"))
name = ARGS[1]
wd = joinpath(WJ, "music", name); out = joinpath(WJ, "ics")
const NL = 8                                                 # finest level = parent resolution
logf = joinpath(wd, "music.conf_log.txt")
minimg1(d) = d - L_BOX * round(d / L_BOX)

# ---- MUSIC's domain shift (levelmin cells) from its log; NOT stored in the HDF5
logtxt = replace(read(logf, String), r"\e\[[0-9;]*m" => "")
m = match(r"shifted by \(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", logtxt)
m === nothing && (m = match(r"shift\w*\D+(-?\d+)\D+(-?\d+)\D+(-?\d+)", logtxt))
m === nothing && error("domain shift not found in $logf")
shift = parse.(Int, m.captures)
say("domain shift (levelmin=6 cells) = $shift: " * m.match)
LMIN = 6
shift_mpc = shift .* (L_BOX / 2^LMIN)

# ---- read the arepo file
f = h5open(joinpath(wd, "ic.hdf5"), "r")
hdr = attrs(f["Header"]); boxsize = hdr["BoxSize"]; posfac = boxsize / L_BOX
zhdr = hdr["Redshift"]; a0 = 1 / (1 + zhdr)
say("arepo: BoxSize=$boxsize (posFac=$posfac), z=$zhdr, MassTable=$(hdr["MassTable"]), NumPart_Total=$(hdr["NumPart_Total"])")
P1x = read(f["PartType1/Coordinates"]) ./ posfac; P1v = read(f["PartType1/Velocities"])
P2x = read(f["PartType2/Coordinates"]) ./ posfac; P2v = read(f["PartType2/Velocities"]); P2m = read(f["PartType2/Masses"])
m8 = hdr["MassTable"][2]
close(f)
n1 = size(P1x, 2); n2 = size(P2x, 2)
@assert eltype(P1x) == Float64 "coordinates are not double precision"
say("level-8 particles: $n1; coarse particles: $n2")
unshift(X) = mod.(X .- shift_mpc, L_BOX)                      # true frame: x_true = x_stored - shift * (L/2^levelmin)
X1 = unshift(P1x); X2 = unshift(P2x)
lev2 = [NL - round(Int, log2(P2m[j] / m8) / 3) for j in 1:n2]
@assert all(abs(log2(P2m[j] / m8) / 3 - round(log2(P2m[j] / m8) / 3)) < 1e-6 for j in 1:n2)
say("coarse particles by level: " * join(["L$l=$(count(==(l), lev2))" for l in sort(unique(lev2))], ", "))
mtot = n1 * m8 + sum(P2m)
say(@sprintf("total MUSIC mass / (256^3 m8) = %.12f", mtot / (m8 * NP^3)))
Vmean_unit = L_BOX^3 / mtot            # V_j = m_j * L^3 / sum(m)  (volume weights relative to the mean)

# ---- level-8 identification by the nearest lattice site (displacements < 0.5 cell)
cellidx(x, lev) = mod(round(Int, x / (L_BOX / 2^lev) - 0.5), 2^lev)          # 0-based cell index at level `lev`
id1 = Vector{Int}(undef, n1)
for j in 1:n1
    id1[j] = lattice_e(cellidx(X1[1, j], NL) , cellidx(X1[2, j], NL), cellidx(X1[3, j], NL))
end
@assert length(unique(id1)) == n1 "level-8 lattice ids are not unique"

# ---- parent ICs
t0 = time()
x_par, p_par, V_par = h5open(joinpath(WJ, "ics", "parent_ics.h5"), "r") do h
    (read(h["x"]), read(h["p"]), read(h["V"]))
end
say(@sprintf("parent ICs read (%.1f s)", time() - t0))

# ---- unit mapping of the velocities: arepo w = v_pec / sqrt(a) [km/s], p = a^2 dx/dt (H0 = 1) = a^{3/2} w / 100
vconv = a0^1.5 / 100
# ---- level-8 mismatch against the parent ICs (same Lagrangian points)
function mismatch(sel)
    dd = Float64[]; dpv = Float64[]; dmag = Float64[]; pmag = Float64[]
    for j in sel
        e = id1[j]; q = lattice_q(e)
        d = 0.0; dm = 0.0; dp = 0.0; pm = 0.0
        for c in 1:3
            dmus = minimg1(X1[c, j] - q[c]); dpar = minimg1(x_par[c, e] - q[c])
            d += (dmus - dpar)^2; dm += dpar^2
            dp += (vconv * P1v[c, j] - p_par[c, e])^2; pm += p_par[c, e]^2
        end
        push!(dd, sqrt(d)); push!(dmag, sqrt(dm)); push!(dpv, sqrt(dp)); push!(pmag, sqrt(pm))
    end
    (; n = length(sel), rms_h = sqrt(mean(abs2, dd)) / H_MESH, max_h = maximum(dd) / H_MESH, med_h = median(dd) / H_MESH,
       rms_disp_h = sqrt(mean(abs2, dmag)) / H_MESH, rel = sqrt(mean(abs2, dd)) / sqrt(mean(abs2, dmag)),
       p_rms_rel = sqrt(mean(abs2, dpv)) / sqrt(mean(abs2, pmag)), p_max_rel = maximum(dpv) / sqrt(mean(abs2, pmag)))
end
zone_ids = Int.(h5open(f -> read(f["ids"]), joinpath(NDIR, @sprintf("%s_B%02d.h5", name, round(Int, BZONE))), "r"))
inzone = falses(NP^3); inzone[zone_ids] .= true
mm_all = mismatch(1:n1)
mm_zone = mismatch(findall(j -> inzone[id1[j]], 1:n1))
@printf "level-8 initial mismatch ALL (%d): rms %.4g h_mesh (%.2f%% of rms displacement %.3f h), max %.4g h, median %.4g h; momentum rms %.3g max %.3g (rel. to rms p)\n" mm_all.n mm_all.rms_h 100mm_all.rel mm_all.rms_disp_h mm_all.max_h mm_all.med_h mm_all.p_rms_rel mm_all.p_max_rel
@printf "level-8 initial mismatch ZONE-N (%d): rms %.4g h_mesh (%.2f%% of rms displacement %.3f h), max %.4g h, median %.4g h; momentum rms %.3g max %.3g\n" mm_zone.n mm_zone.rms_h 100mm_zone.rel mm_zone.rms_disp_h mm_zone.max_h mm_zone.med_h mm_zone.p_rms_rel mm_zone.p_max_rel
missing_zone = count(e -> !(e in Set(id1)), zone_ids)       # zone-N sites not among MUSIC's level-8 particles
say("zone-N sites (B=15) NOT level-8 in MUSIC: $missing_zone of $(length(zone_ids))")
let sel = findall(j -> inzone[id1[j]], 1:n1)           # momentum normalisation: least-squares slope of (vconv * w_MUSIC) on p_parent
    num = 0.0; den = 0.0
    for j in sel, c in 1:3; num += vconv * P1v[c, j] * p_par[c, id1[j]]; den += p_par[c, id1[j]]^2; end
    @printf "  momentum slope (vconv*w_MUSIC vs p_parent, zone N): %.5f  (a^1.5/100 normalisation, a = %.4f)\n" num / den a0
end
# a sanity check on the un-shift: with the wrong sign the mismatch must be huge
let alt = mod.(P1x .+ shift_mpc, L_BOX); j = 1:2000:n1
    dd = [sqrt(sum(c -> minimg1(alt[c, jj] - lattice_q(id1[jj])[c] - (x_par[c, id1[jj]] - lattice_q(id1[jj])[c]))^2, 1:3)) for jj in j]
    @printf "  (check) wrong-sign unshift would give rms mismatch %.3g h\n" sqrt(mean(abs2, dd)) / H_MESH
end

# ---- coarse cells (level, I, J, K) and coverage check of the lattice
cell2 = Matrix{Int}(undef, 3, n2)
for j in 1:n2, c in 1:3; cell2[c, j] = cellidx(X2[c, j], lev2[j]); end
cover = zeros(UInt8, NP^3)
for j in 1:n1; cover[id1[j]] += 0x01; end
for j in 1:n2
    s = 2^(NL - lev2[j]); I0, J0, K0 = cell2[1, j] * s, cell2[2, j] * s, cell2[3, j] * s
    for k in 0:s-1, jj in 0:s-1, i in 0:s-1
        cover[lattice_e(I0 + i, J0 + jj, K0 + k)] += 0x01
    end
end
ncov = count(!=(0x01), cover)
say("level-layout tiling check: lattice sites covered != once: $ncov of $(NP^3) (must be 0)")
ncov == 0 || error("MUSIC level layout does not tile the box")

# ---- conv-MUSIC file (our units)
nT = n1 + n2
x_m = hcat(X1, X2); level = vcat(fill(Int8(NL), n1), Int8.(lev2))
p_m = hcat(vconv .* P1v, vconv .* P2v)
V_m = vcat(fill(m8 * Vmean_unit, n1), P2m .* Vmean_unit)
id_m = vcat(Int32.(id1), zeros(Int32, n2))
cell_m = hcat(Int16.(hcat([[cellidx(X1[c, j], NL) for c in 1:3] for j in 1:n1]...)), Int16.(cell2))
h5open(joinpath(out, "conv_music_$name.h5"), "w") do h
    h["x"] = x_m; h["p"] = p_m; h["V"] = V_m; h["level"] = level; h["id"] = id_m; h["cell"] = cell_m
    a = attrs(h); a["a_start"] = a0; a["domain_shift_levelmin_cells"] = shift; a["levelmin"] = LMIN; a["levelmax"] = NL
    a["vconv"] = vconv; a["n_level8"] = n1; a["n_coarse"] = n2; a["sumV"] = sum(V_m); a["m8_over_mean"] = m8 * Vmean_unit / H_MESH^3
    a["mismatch_all_rms_h"] = mm_all.rms_h; a["mismatch_all_max_h"] = mm_all.max_h; a["mismatch_zone_rms_h"] = mm_zone.rms_h; a["mismatch_zone_max_h"] = mm_zone.max_h
    a["mismatch_zone_med_h"] = mm_zone.med_h; a["mismatch_all_med_h"] = mm_all.med_h; a["rms_disp_h"] = mm_all.rms_disp_h
    a["mom_mismatch_zone_rms_rel"] = mm_zone.p_rms_rel; a["mom_mismatch_all_rms_rel"] = mm_all.p_rms_rel
end
say(@sprintf("wrote conv_music_%s.h5: %d particles (%d L8, %d coarse), sum V = %.6g (L^3 = %.6g)", name, nT, n1, n2, sum(V_m), L_BOX^3))

# ---- conv-merge: the same layout from the parent ICs
function merge_block(I0, J0, K0, s)
    e1 = lattice_e(I0, J0, K0)
    xr = (x_par[1, e1], x_par[2, e1], x_par[3, e1])
    Vs = 0.0; xs = zeros(3); ps = zeros(3)
    for k in 0:s-1, j in 0:s-1, i in 0:s-1
        e = lattice_e(I0 + i, J0 + j, K0 + k); w = V_par[e]
        Vs += w
        for c in 1:3
            xs[c] += w * minimg1(x_par[c, e] - xr[c]); ps[c] += w * p_par[c, e]
        end
    end
    return Vs, [mod(xr[c] + xs[c] / Vs, L_BOX) for c in 1:3], ps ./ Vs
end
x_g = Matrix{Float64}(undef, 3, nT); p_g = similar(x_g); V_g = Vector{Float64}(undef, nT)
for j in 1:n1; e = id1[j]; x_g[:, j] = mod.(x_par[:, e], L_BOX); p_g[:, j] = p_par[:, e]; V_g[j] = V_par[e]; end
for j in 1:n2
    s = 2^(NL - lev2[j])
    V_g[n1+j], x_g[:, n1+j], p_g[:, n1+j] = merge_block(cell2[1, j] * s, cell2[2, j] * s, cell2[3, j] * s, s)
end
# conservation tests (mass, momentum, displacement moment sum V (x - q) with q = cell centre of the particle's own Lagrangian cell)
function qcell(cellv, lev)
    s = L_BOX / 2^lev
    return ((cellv[1] + 0.5) * s, (cellv[2] + 0.5) * s, (cellv[3] + 0.5) * s)
end
mass_err = abs(sum(V_g) - sum(V_par)) / sum(V_par)
mom_par = [sum(V_par .* p_par[c, :]) for c in 1:3]; mom_g = [sum(V_g .* p_g[c, :]) for c in 1:3]
pscale = sum(V_par .* vec(sqrt.(sum(abs2, p_par; dims = 1))))
mom_err = maximum(abs.(mom_g .- mom_par)) / pscale
dm_par = zeros(3); dm_g = zeros(3)
for e in 1:NP^3; q = lattice_q(e); for c in 1:3; dm_par[c] += V_par[e] * minimg1(x_par[c, e] - q[c]); end; end
for j in 1:nT
    q = j <= n1 ? lattice_q(id1[j]) : qcell(cell2[:, j-n1], lev2[j-n1])
    for c in 1:3; dm_g[c] += V_g[j] * minimg1(x_g[c, j] - q[c]); end
end
dm_err = maximum(abs.(dm_g .- dm_par))
dscale = sum(V_par[e] * sqrt(sum(c -> minimg1(x_par[c, e] - lattice_q(e)[c])^2, 1:3)) for e in 1:NP^3)
@printf "conv-merge conservation: |dSumV|/SumV = %.2e; |dP|max/Sum(V|p|) = %.2e; displacement-moment |d Sum V(x-q)|max/Sum V|x-q| = %.2e\n" mass_err mom_err dm_err / dscale
@assert mass_err < 1e-13 && mom_err < 1e-12 && dm_err / dscale < 1e-12 "conservation test failed"
h5open(joinpath(out, "conv_merge_$name.h5"), "w") do h
    h["x"] = x_g; h["p"] = p_g; h["V"] = V_g; h["level"] = level; h["id"] = id_m; h["cell"] = cell_m
    a = attrs(h); a["a_start"] = a0; a["levelmin"] = LMIN; a["levelmax"] = NL; a["n_level8"] = n1; a["n_coarse"] = n2; a["sumV"] = sum(V_g)
    a["mass_err"] = mass_err; a["mom_err"] = mom_err; a["dispmoment_err_rel"] = dm_err / dscale
    a["layout"] = "same particle order/levels/cells as conv_music_<halo>.h5 (merged from parent ICs)"
end
say("wrote conv_merge_$name.h5")
