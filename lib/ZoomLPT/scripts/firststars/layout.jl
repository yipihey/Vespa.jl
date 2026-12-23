# Particle layout of the L28 / L29 initial conditions, from the mask cells and MUSIC's grid metadata alone (CPU only, no displacements).
#
#   julia -t 16 --project=../p10 layout.jl <run dir> <level> [mask cells .h5]        (<run dir>/music_noise from the noise stage of make_ics.sh)
#
# writes <run dir>/{ics.h5 (level, qidx, level_fc + the lattice attributes), ics_tiers.h5, run.toml}: what m2g/sp_ic_st.jl, m2g/ics_write.jl and m2g/species_post.jl read.
# The steps are those of p17/prepare17.jl: tier mask -> mask_layout -> padding search -> tier_rin -> tiered_geometry -> cut |q - q_ref| < R_T; same cells in the same order.
# ics.h5 holds no positions or velocities: m2g/ics_write.jl writes the complete set elsewhere.
using ZoomLPT, HDF5, Printf, TOML
const ZL = ZoomLPT
include(joinpath(@__DIR__, "..", "p13b", "common13.jl")); include(joinpath(@__DIR__, "..", "p13b", "lin13.jl"))
include(joinpath(@__DIR__, "..", "p12", "tiered.jl")); include(joinpath(@__DIR__, "..", "icfast", "fastsrc.jl"))
include(joinpath(@__DIR__, "..", "m2g", "ics_common.jl"))

"tiers, radii and cells of the run, as prepare17.jl with P13_NTIERS=6 P13_RF_KPC=150 P13_RT_RL=16.5 P17_MASK_DIL=2 P17_MASK_BUF=auto"
function run_geometry(noisedir, LEV::Int, maskfile; L=16384.0, levelmin=9, used=0.7, w_factor=0.64, ntiers=6, R_L=0.0575, R_f=0.15, RT0_RL=16.5, rtau_RL=14.2)
    meta = read_m2g_meta(noisedir)
    mask = h5open(maskfile, "r") do h
        lv = Int(read(HDF5.attributes(h)["lvl"]))
        ZL.build_tier_mask(Int.(read(h["cells"])), lv; lmax=LEV, K=LEV - lv, dil=2, buf=max(1, ceil(Int, 17 * (L / 2.0^LEV) / (L / 2.0^lv) - 1e-9)))
    end
    qc0 = collect(Float64.(ZL.mask_centre(mask, L)))
    levs = [ZL.MusicLevel(l, (0, 0, 0), meta.lev[l].poff_abs, meta.lev[l].pn, Dict{Symbol,Array{Float64,3}}()) for l in levelmin:LEV]
    m1 = ZL.MusicFields(levelmin, LEV, L, 4, meta.shift, levs)
    q_ref = collect(ZL.music_level_center(m1, LEV; near=qc0)); origin = ZL.lattice_origin(m1, LEV)
    layout(R_T) = ZL.mask_layout(mask; R_f, R_T, L, n_tiers_sph=ntiers, levelmin, R_L, w_factor)
    # MUSIC's padding follows from the design radius RT0; it must be the padding of the noise stage
    RT0 = RT0_RL * R_L; lay0 = layout(RT0); lmax = lay0.lmax; dxf = lay0.dx_f; J = lay0.J
    Rcov0 = RT0 * (1 + w_factor) + 4lay0.h_top / 2 + lay0.h_top
    E_f = (lay0.tiers[1].r_out + 3.5 * dxf * 2) / used + dxf
    fits(G) = all(t -> (t.j == J - 1 ? Rcov0 : t.r_out) + 3.5 * t.d <= used * G[lmax-t.j-levelmin+1] * (1 + 1e-9), lay0.tiers)
    pad = 16; G = ZL.music_patch_extents(; E_f, lmax, levelmin, padding=pad, L)
    while !fits(G); pad += 1; G = ZL.music_patch_extents(; E_f, lmax, levelmin, padding=pad, L); end
    mpad = parse(Int, match(r"pad=(\d+)", readline(joinpath(noisedir, "layout.txt"))).captures[1])
    pad == mpad || error("padding $pad here, $mpad in $noisedir/layout.txt: the noise stage was run with other settings")
    # R_T: the shell where the optical-depth criterion of prepare17.jl put it (measured r_tau = 14.2 R_L), rounded down to 0.1 R_L
    R_T = floor(rtau_RL * R_L / (0.1R_L) + 1e-9) * 0.1R_L
    lay = layout(R_T); lay.J == J && lay.lmax == lmax || error("tier count changed with R_T")
    t = 4lay.h_top; Rcov = lay.R_S + t / 2 + lay.h_top
    rin, _ = tier_rin(lay, Rcov; lmax, levelmin, G, L, used_frac=used); rin = Dict{Int,Any}(rin); ZL.mask_rin!(rin, mask)
    geo = tiered_geometry(m1; q_ref, origin, rin, smax=R_T + 4lay.h_top)
    return (; mask, qc0, q_ref, origin, lay, geo, R_T, R_f, R_L, t, L, pad)
end

"write level, qidx (cell - q_ref cell) of the cells with centre inside R_T, levels ascending, i fastest; returns the count per level"
function write_layout(path, g; a_start, chunk=1 << 24)
    geo = [x for x in g.geo if !isempty(x.sel)]; keep = Vector{Vector{Int}}()
    for x in geo
        n = x.n; r2(s) = (q = s - 1; x.ax[1][q%n[1]+1]^2 + x.ax[2][(q÷n[1])%n[2]+1]^2 + x.ax[3][q÷(n[1]*n[2])+1]^2)
        nt = Threads.nthreads(); m = length(x.sel); part = Vector{Vector{Int}}(undef, nt)
        Threads.@threads for t in 1:nt; part[t] = filter(s -> sqrt(r2(s)) < g.R_T, view(x.sel, div((t - 1) * m, nt)+1:div(t * m, nt))); end
        push!(keep, reduce(vcat, part)); empty!(x.sel)
    end
    ok = findall(!isempty, keep); geo = geo[ok]; keep = keep[ok]; cnt = length.(keep); N = sum(cnt)
    lat = [ZL._dz_level_lattice(g.L, x.level, g.origin, g.q_ref) for x in geo]
    h5open(path, "w") do h
        a = HDF5.attributes(h)
        a["format"] = "deepzoom-ics/2"; a["layout_only"] = 1; a["n"] = N; a["a_start"] = a_start; a["R_T"] = g.R_T; a["R_N"] = g.R_T; a["q_ref"] = g.q_ref
        a["q_ref_level"] = g.origin.level; a["q_ref_idx2"] = join(string.(g.origin.idx2), ","); a["boxlength"] = g.L
        a["qrel_mode"] = "lattice"; a["V_mode"] = "level"; a["qidx_type"] = "Int16"
        a["levels"] = Int64[x.level for x in geo]; a["level_count"] = Int64.(cnt); a["level_dx"] = first.(lat); a["level_V"] = first.(lat) .^ 3
        h["level_fc"] = [lat[i][2][c] for c in 1:3, i in eachindex(lat)]
        ch = min(1 << 20, N)
        dl = create_dataset(h, "level", datatype(UInt8), dataspace((N,)); chunk=(ch,)); dq = create_dataset(h, "qidx", datatype(Int16), dataspace((3, N)); chunk=(3, ch))
        o = 0
        for (i, x) in enumerate(geo)
            n = x.n; dx, fc = lat[i]; s = keep[i]
            qi = [(v = round.(Int, x.ax[c] ./ dx .- 0.5 .+ fc[c]); v) for c in 1:3]          # cell index relative to the q_ref cell, per axis (range checked by Int16() below)
            for c0 in 1:chunk:length(s)
                c1 = min(c0 + chunk - 1, length(s)); Q = Matrix{Int16}(undef, 3, c1 - c0 + 1)
                Threads.@threads for e in c0:c1
                    q = s[e] - 1; j = e - c0 + 1
                    @inbounds Q[1, j] = Int16(qi[1][q%n[1]+1]); @inbounds Q[2, j] = Int16(qi[2][(q÷n[1])%n[2]+1]); @inbounds Q[3, j] = Int16(qi[3][q÷(n[1]*n[2])+1])
                end
                dq[:, o+c0:o+c1] = Q; dl[o+c0:o+c1] = fill(UInt8(x.level), c1 - c0 + 1)
            end
            o += length(s)
        end
    end
    return Dict(x.level => c for (x, c) in zip(geo, cnt))
end

function main(rundir, LEV, maskfile)
    g = run_geometry(joinpath(rundir, "music_noise"), LEV, maskfile); lay = g.lay; K = ZL.ntiers(g.mask)
    a0 = 1 / (1 + ZSTART13); zend = 10.0; tmp = joinpath(rundir, "ics.h5.part")
    cnt = write_layout(tmp, g; a_start=a0); mv(tmp, joinpath(rundir, "ics.h5"); force=true)
    h5open(joinpath(rundir, "ics_tiers.h5"), "w") do h
        h["r_out"] = [t.r_out for t in lay.tiers]; h["r_in"] = [t.r_in for t in lay.tiers]; h["d"] = [t.d for t in lay.tiers]
        ZL.write_tier_mask(h, g.mask); h["mask_centre"] = g.qc0; h["n_mask_tiers"] = K
    end
    p(f) = joinpath(abspath(rundir), f)
    cfg = Dict{String,Any}("name" => "zoom_layout", "table" => p("table.h5"), "ics" => p("ics.h5"), "tiers" => p("ics_tiers.h5"), "Omega_m" => OMC13 + OMB13, "NB" => lay.NB, "L" => lay.L_dom,
        "h_top" => lay.h_top, "levelmax" => lay.lmax, "dx_fine" => lay.dx_f, "J" => lay.J, "a_start" => a0, "a_end" => 1 / (1 + zend), "z_end_requested" => zend, "z_end_valid" => zend,
        "R_f" => g.R_f, "mask_tiers" => K, "R_N" => g.R_T, "R_T" => g.R_T, "R_S" => lay.R_S, "t" => g.t, "R_L" => g.R_L, "target_centre" => g.qc0, "target_nu" => 3.0,
        "n_particles" => sum(values(cnt)), "tier_d" => [t.d for t in lay.tiers], "tier_rout" => [t.r_out for t in lay.tiers], "tier_eps" => [t.eps for t in lay.tiers], "source_mode" => "all")
    open(io -> TOML.print(io, cfg), joinpath(rundir, "run.toml"), "w")
    for l in sort!(collect(keys(cnt))); @printf("level %d: %d particles\n", l, cnt[l]); end
    @printf("LAYOUT DONE: %d particles, levels %d..%d, R_T %.4f h^-1 Mpc, MUSIC padding %d\n", sum(values(cnt)), extrema(keys(cnt))..., g.R_T, g.pad)
end
abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS[1], parse(Int, ARGS[2]), length(ARGS) > 2 ? ARGS[3] : joinpath(@__DIR__, "data", "mask_c5b_lag2_cells.h5"))
