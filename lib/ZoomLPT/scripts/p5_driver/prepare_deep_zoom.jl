# P5 (ADR-0008): end-to-end driver.  `prepare_deep_zoom(spec; workdir)` -> run directory with
#     music_*/ (configs, logs, ic.hdf5 of every MUSIC2-deep run)   ics.h5 (hybrid particles)   table.h5 (outside table)   run.toml (BlockAMR config)   provenance.toml
# Needs the GPU project (CUDA for the table):  JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen ...
# MUSIC runs are separate processes (project lib/ZoomLPT/scripts, MUSIC_LIB = P1's music2-deep build), ONE at a time (pgrep guard), 16 threads.
using CUDA, FFTW, HDF5, TOML, Printf, Statistics, LinearAlgebra, SHA, Dates
import ZoomLPT; const ZL = ZoomLPT
using ZoomLPT: DeepZoomSpec
include(joinpath(@__DIR__, "..", "filtertable.jl"))          # read_music_T, supergauss, sigma8_integral, loglog_interp, write_tf_table

const MUSIC_LIB_DEEP = "/zpool/nvme/data/tabel_scratch/deepzoom/p1/build-deep/libmusic_capi.so"
const SCRIPTS_PROJECT = joinpath(@__DIR__, "..")
const TF_UNFILTERED = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpC/tf_unfiltered.txt"      # EH T from MUSIC (WP-C), camb_file layout
const TF_SIGMA_NOM = 0.8159
include(joinpath(@__DIR__, "..", "p6a", "target_select.jl"))      # P6a: FoF halo selection from a parent PM run, sub-target selection in a zoom output

# ----------------------------------------------------------------------------------------------------------------------------
# MUSIC job (fresh process, watchdog, one at a time)
# ----------------------------------------------------------------------------------------------------------------------------
function music_busy()
    out = read(ignorestatus(`pgrep -u $(ENV["USER"]) -fa "MUSIC|music_capi|music_job"`), String)
    any(l -> !occursin("pgrep", l) && !isempty(strip(l)), split(out, '\n'))
end

"Run one MUSIC2-deep job; returns the HDF5 path.  Writes the conf, log and ic.hdf5 into `wd`.  Waits while another MUSIC run is active."
function run_music_job(wd; spec::DeepZoomSpec, levelmax, levelmin=spec.levelmin, lpt2, ref_center, ref_extent, transfer_file, sigma_8, padding=8, force=false)
    out = joinpath(wd, "ic.hdf5")
    isfile(out) && !force && return out
    mkpath(wd)
    while music_busy(); @info "another MUSIC run is active; waiting" wd; sleep(20); end
    c = spec.cosmology
    code = """
    using MusicLib # music_job
    spec = MusicSpec(boxlength=$(spec.boxlength), zstart=$(spec.zstart), levelmin=$(levelmin), levelmax=$(levelmax),
                     Omega_m=$(c.Omega_m), Omega_L=$(c.Omega_L), Omega_b=$(c.Omega_b), H0=$(c.H0), nspec=$(c.n_s), zero_radiation=true,
                     rng=:panphasia, panphasia_descriptor=$(repr(spec.descriptor)), format=:generic, filename="ic.hdf5",
                     use_2LPT=$(lpt2), transfer="eisenstein", sigma_8=$(sigma_8),
                     ref_extent=$(repr(ref_extent)), ref_center=$(repr(ref_center)), padding=$(padding))
    conf = joinpath($(repr(wd)), "music.conf")
    MusicLib.write_config(spec, conf; filename=$(repr(out)), numthreads=16)
    txt = read(conf, String)
    txt = replace(txt, r"transfer\\s*=\\s*eisenstein" => "transfer     = camb_file")
    txt = replace(txt, "[cosmology]\\n" => "[cosmology]\\ntransfer_file = $(transfer_file)\\n")
    # MUSIC2 BUG (region_generator.cc, P6a): `std::remove_if(temp.begin(), temp.end(), isspace)` without erase leaves the last k characters of the string duplicated
    # (k = removed blanks), so "ref_center = a, b, 0.1631" is parsed as c = 0.163131 (a 3e-5 box shift).  Write these triples WITHOUT blanks.
    lns = split(txt, '\\n')
    for (i, ln) in enumerate(lns)
        if startswith(ln, "ref_center") || startswith(ln, "ref_extent")
            kk, vv = split(ln, '=', limit=2)
            lns[i] = string(rstrip(kk), " = ", replace(vv, " " => ""))
        end
    end
    txt = join(lns, '\\n')
    write(conf, txt)
    open(joinpath($(repr(wd)), "build_info.txt"), "w") do io
        for (k, v) in MusicLib.build_info(); println(io, k, " = ", v); end
        println(io, "libpath = ", MusicLib.libpath())
    end
    MusicLib.set_threads!(16)
    rc = MusicLib.music_generate_in(conf, $(repr(wd)))
    rc == 0 || error("MUSIC failed rc=\$rc: " * MusicLib.last_error())
    """
    env = copy(ENV); env["MUSIC_LIB"] = MUSIC_LIB_DEEP
    for attempt in 1:3
        p = run(pipeline(setenv(`$(Base.julia_cmd()) --project=$SCRIPTS_PROJECT -e $code`, env), stdout=joinpath(wd, "stdout.txt"), stderr=joinpath(wd, "stderr.txt")); wait=false)
        t0 = time()
        while process_running(p) && time() - t0 < 3600; sleep(2); end
        if process_running(p); kill(p); wait(p); @warn "MUSIC job hung; retrying" wd attempt; continue; end
        isfile(out) && success(p) && return out
    end
    error("MUSIC job failed (see $wd/stderr.txt)")
end

# ----------------------------------------------------------------------------------------------------------------------------
# transfer functions
# ----------------------------------------------------------------------------------------------------------------------------
function read_camb13(path)
    rows = Vector{Vector{Float64}}()
    for ln in eachline(path)
        (startswith(ln, "#") || isempty(strip(ln))) && continue
        push!(rows, parse.(Float64, split(ln)))
    end
    return reduce(hcat, rows)'          # n × 13
end

"""
Filtered table T·W (columns 2,3,7,11,12 multiplied, ≥ 1e-30·T) and the σ₈ of the filtered run, σ₈·√(I_f/I_u) (WP-C recalibration; the residual is 4e-5).
`W(k) = exp(−(k/k_c)^n)`.
"""
function filter_camb_table(inpath, outpath, kc, n; nspec, sigma8)
    A = read_camb13(inpath)
    k = A[:, 1]; T = A[:, 7]
    W(kk) = supergauss(kk, kc, n)
    B = copy(A)
    for c in (2, 3, 7, 11, 12); B[:, c] = max.(A[:, c] .* W.(k), 1e-30 .* A[:, c]); end
    open(outpath, "w") do io
        println(io, "# k T_cdm T_b photon nu mass_nu T_tot no_nu total_de Weyl Tv_cdm Tv_b vb-vc   (T x W, super-Gaussian k_c=$kc n=$n; P5 driver)")
        for i in axes(B, 1)
            @printf(io, "%.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e\n", B[i, :]...)
        end
    end
    Iu = sigma8_integral(k, T, kk -> 1.0; nspec); If = sigma8_integral(k, T, W; nspec)
    return sigma8 * sqrt(If / Iu)
end

# ----------------------------------------------------------------------------------------------------------------------------
# parent run: target selection and the local criterion
# ----------------------------------------------------------------------------------------------------------------------------
Rlag(M, Ωm) = cbrt(3M / (4π * 2.77536627e11 * Ωm))           # Lagrangian radius of a mass M [Msun/h] in Mpc/h

"""
Top-hat-smoothed (radius R) linear overdensity of the parent field `δ` (periodic, N³ cells, box L) and the position of its maximum (Mpc/h, cell centre).
"""
function select_peak(δ::Array{Float64,3}, L, R)
    N = size(δ, 1); F = rfft(δ)
    kf = 2π / L
    kx = [kf * i for i in 0:N÷2]; ky = [kf * (j <= N ÷ 2 ? j : j - N) for j in 0:N-1]
    W = similar(real.(F))
    for k in 1:N, j in 1:N, i in 1:N÷2+1
        kk = sqrt(kx[i]^2 + ky[j]^2 + ky[k]^2) * R
        W[i, j, k] = kk < 1e-3 ? 1.0 : 3 * (sin(kk) - kk * cos(kk)) / kk^3
    end
    δR = irfft(F .* W, N)
    imax = argmax(δR)
    return ((Tuple(imax) .- 0.5) .* (L / N)), maximum(δR)
end

"Cells of the parent field within `rmax` of `qc` (min image): (qrel 3×m, δ, V)."
function cells_near(δ::Array{Float64,3}, L, qc, rmax)
    N = size(δ, 1); dx = L / N
    lo = floor.(Int, (qc .- rmax) ./ dx); hi = ceil.(Int, (qc .+ rmax) ./ dx)
    q = Vector{NTuple{3,Float64}}(); d = Float64[]
    for k in lo[3]:hi[3], j in lo[2]:hi[2], i in lo[1]:hi[1]
        x = ((i + 0.5) * dx - qc[1], (j + 0.5) * dx - qc[2], (k + 0.5) * dx - qc[3])
        x[1]^2 + x[2]^2 + x[3]^2 < rmax^2 || continue
        push!(q, x); push!(d, δ[mod(i, N)+1, mod(j, N)+1, mod(k, N)+1])
    end
    return reduce(hcat, [collect(x) for x in q]), d, fill(dx^3, length(d))
end


"""
    resolve_halo_target(spec, workdir, tf_in, a0, log_; force) -> NamedTuple

Target mode (b): MUSIC unigrid 1LPT+2LPT parent at `halo.level` (default 8), periodic GPU PM to `halo.z`, FoF, choice by mass bin and `pick` (see `target_select.jl`).
"""
function resolve_halo_target(spec::DeepZoomSpec, workdir, tf_in, a0, log_; force=false)
    L = spec.boxlength; c = spec.cosmology; Ωm = c.Omega_m
    hl = spec.target.halo; plev = get(hl, :level, 8)
    dpm1 = joinpath(workdir, "music_pmparent_1lpt"); dpm2 = joinpath(workdir, "music_pmparent_2lpt")
    for (dd, l2) in ((dpm1, false), (dpm2, true))
        run_music_job(dd; spec, levelmin=plev, levelmax=plev, lpt2=l2, ref_center=(0.5, 0.5, 0.5), ref_extent=(0.2, 0.2, 0.2), transfer_file=tf_in, sigma_8=c.sigma_8, force)
    end
    rdp(dd) = ZL.read_music_generic(joinpath(dd, "ic.hdf5"); boxlength=L, shift=ZL.music_domain_shift(joinpath(dd, "music.conf_log.txt")), fields=(:delta, :dx, :dy, :dz))
    pm1 = rdp(dpm1); pm2 = rdp(dpm2); Dpm = ZL.music_dplus_start(joinpath(dpm1, "music.conf_log.txt"))
    lv1 = ZL.music_level(pm1, plev); lv2 = ZL.music_level(pm2, plev)
    Np_ = 2^plev
    ps1 = reshape(ZL.music_psi1(lv1, L, Dpm), Np_^3, 3); ps2 = reshape(ZL.music_psi2(lv2, lv1, L, Dpm), Np_^3, 3)
    sel = select_halo_target(ZL, hl, ps1, ps2, L, Ωm, a0; log_)
    h5open(joinpath(workdir, "target_candidates.h5"), "w") do h
        h["qc"] = collect(sel.qc); h["mass"] = sel.mass; h["cand_mass"] = sel.candidates.mass; h["cand_d_iso_R"] = sel.candidates.d_iso_R; h["cand_index"] = sel.candidates.index
    end
    return sel
end

# ----------------------------------------------------------------------------------------------------------------------------
# the driver
# ----------------------------------------------------------------------------------------------------------------------------
tomlify(x) = x isa NamedTuple ? Dict{String,Any}(string(k) => tomlify(v) for (k, v) in pairs(x)) : x isa Dict ? Dict{String,Any}(string(k) => tomlify(v) for (k, v) in x) :
             x isa Tuple ? collect(x) : x isa Function ? "function:" * string(x) : x isa Symbol ? string(x) : x isa Nothing ? "none" : x
slurp(p) = isfile(p) ? read(p, String) : ""

"""
    prepare_deep_zoom(spec::DeepZoomSpec; workdir, dry_run=false, n_steps=40, force=false) -> NamedTuple

dry_run = true: run only the 1LPT MUSIC jobs and stop right after the displacement-provider decision (reports the clear error beyond level 25).
"""
function prepare_deep_zoom(spec::DeepZoomSpec; workdir::AbstractString, dry_run::Bool=false, n_steps::Int=40, force::Bool=false)
    t00 = time(); mkpath(workdir)
    L = spec.boxlength; c = spec.cosmology; Ωm = c.Omega_m
    log_(s...) = (println(s...); open(joinpath(workdir, "driver.log"), "a") do io; println(io, s...); end)
    log_("== prepare_deep_zoom ", spec.name, " ", Dates.now())
    D_end = ZL.growth_D(1 / (1 + spec.z_end); Ωm); a0 = 1 / (1 + spec.zstart); D_start = ZL.growth_D(a0; Ωm)
    # --- transfer tables
    tf_in = isempty(spec.transfer) ? TF_UNFILTERED : spec.transfer
    kNyq = π * 2^spec.levelmin / L; kc = spec.filter_kc_fac * kNyq
    tf_out = joinpath(workdir, "tf_outside.txt")
    sig_out = filter_camb_table(tf_in, tf_out, kc, spec.filter_n; nspec=c.n_s, sigma8=c.sigma_8)
    log_(@sprintf("transfer: inside %s (σ8 %.4f); outside T·W k_c = %.4f h/Mpc (%.2f k_Nyq(%d)), n = %g, σ8_f = %.8f", tf_in, c.sigma_8, kc, spec.filter_kc_fac, spec.levelmin, spec.filter_n, sig_out))
    # --- parent run, target, local criterion
    nested_rtau = spec.rtau_source === :nested           # P6b: r_τ on the embedded field's own nested δ (the parent run is then not needed)
    dp = joinpath(workdir, "music_parent"); lp = spec.parent_level
    local δp = nothing
    if !nested_rtau
        run_music_job(dp; spec, levelmin=lp, levelmax=lp, lpt2=false, ref_center=(0.5, 0.5, 0.5), ref_extent=(0.2, 0.2, 0.2), transfer_file=tf_in, sigma_8=c.sigma_8, force)
        # parent is unigrid: levelmin := lp; MUSIC wants levelmin ≤ levelmax, so the job above used spec.levelmin..lp unless lp == levelmin: read the top level (unigrid-like) below
        mp = ZL.read_music_generic(joinpath(dp, "ic.hdf5"); boxlength=L, shift=ZL.music_domain_shift(joinpath(dp, "music.conf_log.txt")), fields=(:delta,))
        Dm = ZL.music_dplus_start(joinpath(dp, "music.conf_log.txt"))
        log_(@sprintf("parent run: levels %d..%d, D+_start(MUSIC) = %.7f vs growth_D = %.7f (rel %.1e)", mp.levelmin, mp.levelmax, Dm, D_start, Dm / D_start - 1))
        lev = ZL.music_level(mp, lp); lev.n == (2^lp, 2^lp, 2^lp) || error("parent level $lp is not full-box; use parent_level = levelmax of a unigrid parent")
        δp = ZL.music_unshift(mp, lp, ZL.music_delta(lev, Dm))
    end
    if haskey(spec.target, :halo)
        sel = resolve_halo_target(spec, workdir, tf_in, a0, log_; force)
        qc0 = collect(sel.qc); RL = sel.R_L
    elseif haskey(spec.target, :centre)
        qc0 = collect(Float64.(spec.target.centre)); RL = haskey(spec.target, :R_L) ? Float64(spec.target.R_L) : haskey(spec.target, :mass) ? Rlag(spec.target.mass, Ωm) : NaN
        log_("target: centre ", qc0)
    else
        RL = Rlag(spec.target.mass, Ωm); Rsel = max(RL, 2 * L / 2^lp)
        q0, dmax = select_peak(δp, L, Rsel)
        qc0 = collect(q0)
        log_(@sprintf("target: M = %.3g Msun/h, R_L = %.4f Mpc/h, top-hat(%.3f) peak δ_lin(z=0) = %.3f at %s", spec.target.mass, RL, Rsel, dmax, string(round.(qc0, digits=4))))
    end
    "r_τ from the nested cells of a MUSIC hierarchy (every level's own cells tile space exactly): the embedded field's own top-hat profile about the patch centre (P6b)."
    function rN_nested_src(src0)
        radii = exp.(range(log(2 * src0.level_dx[end]), log(0.25 * src0.L), length=240))
        y = D_end .* ZL.tophat_profile(src0.qrel, src0.delta, src0.V, radii)
        return ZL.crossing_radius(radii, y, spec.tau; rstart=radii[1]), radii, y
    end
    function rN_prepass(R_guess)
        local rt0, radii0, y0, src0, lay0
        for it in 1:4
            # the pre-pass only needs δ about the target: a finest patch of half-extent 1.8 R_guess + 8 dx, MUSIC padding 12 (no zone-S layout, no P1d padding rule)
            lmax0 = spec.levelmax !== nothing ? spec.levelmax : max(spec.levelmin + 2, ceil(Int, log2(L * spec.fine_per_RN / R_guess)))
            E0 = 1.8 * R_guess + 8 * L / 2.0^lmax0
            lay0 = (; lmax=lmax0, ref_extent=2 * E0 / L, padding=12, E_f=E0)
            ctr = Tuple(qc0 ./ L); ex = (lay0.ref_extent, lay0.ref_extent, lay0.ref_extent)
            d = joinpath(workdir, "music_rtau"); fp = joinpath(d, "layout.txt")
            finger = @sprintf("pad=%d lmax=%d ext=%.17g ctr=%s 1lpt", lay0.padding, lay0.lmax, lay0.ref_extent, string(ctr))
            stale = !(isfile(fp) && read(fp, String) == finger)
            run_music_job(d; spec, levelmax=lay0.lmax, lpt2=false, ref_center=ctr, ref_extent=ex, transfer_file=tf_in, sigma_8=c.sigma_8, padding=lay0.padding, force=force || stale)
            write(fp, finger)
            m0 = ZL.read_music_generic(joinpath(d, "ic.hdf5"); boxlength=L, shift=ZL.music_domain_shift(joinpath(d, "music.conf_log.txt")), fields=(:delta,))
            Dm0 = ZL.music_dplus_start(joinpath(d, "music.conf_log.txt"))
            q0 = collect(ZL.music_level_center(m0, m0.levelmax; near=qc0))
            dummy = ld -> (zeros(ld.n..., 3), nothing, zeros(3), zeros(3))
            src0 = ZL.nested_sources(m0, nothing; q_ref=q0, D=Dm0, provider=dummy, origin=ZL.lattice_origin(m0, m0.levelmax))
            rt0, radii0, y0 = rN_nested_src(src0)
            log_(@sprintf("r_τ pre-pass %d: R_guess = %.4f, finest patch half-extent E_f = %.4f -> r_τ = %.4f (nested cells, levels %d..%d)", it, R_guess, lay0.E_f, rt0, m0.levelmin, m0.levelmax))
            (isnan(rt0) || rt0 > 0.8 * lay0.E_f) || break
            R_guess = isnan(rt0) ? 1.5 * R_guess : 1.4 * rt0
        end
        return rt0, radii0, y0
    end
    function rN_of(qc)
        nested_rtau && return (NaN, Float64[], Float64[])
        rmax = min(0.3L, 25.0)
        qr, dd, VV = cells_near(δp, L, qc, rmax)
        radii = exp.(range(log(max(0.5 * (isnan(RL) ? 0.5 : RL), 3 * L / 2^lp)), log(rmax * 0.95), length=200))
        y = D_end .* ZL.tophat_profile(qr, dd, VV, radii)
        rt = ZL.crossing_radius(radii, y, spec.tau; rstart=radii[1])
        return rt, radii, y
    end
    if nested_rtau
        rt, radii, y = rN_prepass(spec.R_N !== nothing ? spec.R_N : spec.R_N_guess)
        h5open(joinpath(workdir, "rtau_profile.h5"), "w") do h; h["r"] = radii; h["Ddelta_bar"] = y; HDF5.attributes(h)["r_tau"] = rt; HDF5.attributes(h)["tau"] = spec.tau; HDF5.attributes(h)["D_end"] = D_end; end
    else
        rt, radii, y = rN_of(qc0)
    end
    R_N = spec.R_N !== nothing ? spec.R_N : rt
    isnan(R_N) && error("r_τ not found: D(z_end)·δ̄(<r) never crosses τ = $(spec.tau) (profile at first radius $(y[1]); the target does not collapse by z_end?)")
    log_(@sprintf("region: τ = %.2f, D(z_end = %g) = %.5f -> r_τ = %.4f Mpc/h (%.2f R_L); R_N = %.4f, R_T = %.4f", spec.tau, spec.z_end, D_end, rt, rt / RL, R_N, spec.shell_factor * R_N))
    # --- zone-S width w FIRST (table validity), the MUSIC region follows (P6a).  Iterate: layout(w) -> MUSIC (4 jobs) -> sources -> the w the validity needs; stop when w is not larger.
    #     MUSIC puts the finest patch (half-extent E_f ~ R_N) at the centre; its padding is sized so that the level of the topgrid spacing covers R_S + t/2 + margin.
    dry_run && error("dry_run is not supported by the P6a driver (use the P5 history for the dry33 case)")
    R_T = spec.shell_factor * R_N
    w = spec.w_factor * R_T
    local lay, in1, in2, out1, out2, sh, Din, Dout, q_ref, origin, src_in, src_out, mpsi, ic, NS, vr, paths, center, provider
    paths = Dict{String,String}()
    for itw in 1:6
        lay = ZL.deep_zoom_layout(spec, R_N, w)
        # P6b: the displacement provider.  :auto = MUSIC's own displacements up to level `deepdisp_above`, beyond that the DeepDisp provider (a fresh stateful instance per hierarchy)
        provider = spec.psi_provider === :auto ? (ZL.is_deep(spec, lay.lmax) ? :deepdisp : :music) : spec.psi_provider
        mkprov() = provider === :deepdisp ? ZL.DeepDisp.deepdisp_provider(order=2) : provider
        log_(@sprintf("layout %d: w = %.4g (R_S = %.4g), l_max %d, l_top %d (h_top %.4e = %g dx_fine), n_amr %d, E_f = %.4g, MUSIC padding %d, NB %d (L_dom %.4g), fine cells %.3g",
                      itw, w, lay.R_S, lay.lmax, lay.l_top, lay.h_top, lay.h_top / lay.dx_fine, lay.n_amr, lay.E_f, lay.padding, lay.NB, lay.L_dom, lay.n_fine_cells))
        lay.n_fine_cells > 3e8 && error("the fine region would have $(lay.n_fine_cells) cells: reduce fine_per_RN or enlarge the topgrid spacing (n_amr)")
        center = Tuple(qc0 ./ L); ext = (lay.ref_extent, lay.ref_extent, lay.ref_extent)
        finger = @sprintf("pad=%d lmax=%d ext=%.17g ctr=%s lpt", lay.padding, lay.lmax, lay.ref_extent, string(center))
        jobs = [("inside_1lpt", false, tf_in, c.sigma_8), ("inside_2lpt", true, tf_in, c.sigma_8), ("outside_1lpt", false, tf_out, sig_out), ("outside_2lpt", true, tf_out, sig_out)]
        for (nm, l2, tf, sg) in jobs
            t0 = time(); d = joinpath(workdir, "music_" * nm); fp = joinpath(d, "layout.txt")
            stale = !(isfile(fp) && read(fp, String) == finger)
            paths[nm] = run_music_job(d; spec, levelmax=lay.lmax, lpt2=l2, ref_center=center, ref_extent=ext, transfer_file=tf, sigma_8=sg, padding=lay.padding, force=force || stale)
            write(fp, finger)
            log_(@sprintf("MUSIC %-13s %.1f s%s", nm, time() - t0, stale ? "" : " (cached)"))
        end
        rd(nm) = begin
            d = joinpath(workdir, "music_" * nm)
            sh = ZL.music_domain_shift(joinpath(d, "music.conf_log.txt"))
            # δ always; displacements only if the MUSIC provider is going to be used (levelmax ≤ 25: the dx/dy/dz datasets of deep runs are noise but harmless to skip)
            fl = provider === :music ? (:delta, :dx, :dy, :dz) : (:delta,)
            ZL.read_music_generic(joinpath(d, "ic.hdf5"); boxlength=L, shift=sh, fields=fl), sh, ZL.music_dplus_start(joinpath(d, "music.conf_log.txt"))
        end
        in1, sh, Din = rd("inside_1lpt"); out1, sh2, Dout = rd("outside_1lpt")
        sh == sh2 || error("inside and outside domain shifts differ: $sh vs $sh2")
        for (a, b) in zip(in1.levels, out1.levels)
            (a.start == b.start && a.n == b.n) || error("inside and outside runs have different level-$(a.level) layouts (the region must be identical)")
        end
        q_ref = collect(ZL.music_level_center(in1, in1.levelmax; near=qc0))
        origin = ZL.lattice_origin(in1, in1.levelmax)
        # the MUSIC patches against the layout's guarantee, and the target against the patch centre (must be within a few finest cells: the P6a bug fix of the blank-in-triple parse)
        off = q_ref .- qc0
        log_(@sprintf("finest patch centre offset from the target: %s h^-1Mpc = %.2f finest cells; domain shift %s", string(round.(off, sigdigits=3)), maximum(abs, off) / lay.dx_fine, string(sh)))
        Gact = fill(Inf, length(in1.levels))
        for (il, lev) in enumerate(in1.levels)
            lev.level == in1.levelmin && continue
            st = ZL.music_true_start(in1, lev.level); dxl = L / 2.0^lev.level
            cl = [Float64(origin.idx2[a]) / 2.0^(origin.level - lev.level + 1) for a in 1:3]
            half = minimum(min(cl[a] - st[a], st[a] + lev.n[a] - cl[a]) for a in 1:3) * dxl
            Gact[il] = half
            half >= lay.G[il] * (1 - 1e-9) || @warn "MUSIC level $(lev.level) patch half-extent $half is below the layout's guarantee $(lay.G[il])"
        end
        if ZL.is_deep(spec, lay.lmax)       # P1d production rules, on the ACTUAL MUSIC patches (error with the numbers)
            rc = ZL.deep_rules_check(spec, lay.lmax; padding=lay.padding, G=Gact, l_top=lay.l_top, Rcov=lay.Rcov, R_T)
            log_(@sprintf("P1d rules: root %d^3, padding %d (>= %d), used/inscribed: outside level %d %.3f, inside level %d %.3f (limit %.2f)", 2^spec.levelmin, lay.padding, spec.deep_pad, lay.l_top, rc.r_top, rc.l_in, rc.r_in, spec.used_frac))
        end
        if provider === :music && lay.lmax > 25
            msg = try; ZL.nested_sources(in1, nothing; q_ref, D=Din, provider=:music); "no error?!"; catch e; sprint(showerror, e); end
            log_("provider check: ", msg); error(msg)
        end
        in2, _, _ = rd("inside_2lpt"); out2, _, _ = rd("outside_2lpt")
        tprov = @elapsed begin
            src_in = ZL.nested_sources(in1, in2; q_ref, D=Din, provider=mkprov(), origin)
            src_out = ZL.nested_sources(out1, out2; q_ref, D=Dout, provider=mkprov(), origin)
        end
        log_(@sprintf("displacement provider %s: %.1f s (inside + outside)", string(provider), tprov))
        log_(@sprintf("sources: inside %d cells, outside %d cells, tiling err %.1e / %.1e; levels %s", length(src_in), length(src_out), ZL.nested_check_tiling(src_in), ZL.nested_check_tiling(src_out), string(src_in.levels)))
        mpsi = ZL.nested_mean_psi(src_in, R_T)
        # the w the validity needs (zone-S coverage not enforced here: h_top = huge); grows x1.2 like the P5 loop
        wn = w; vr = nothing
        for g in 1:16
            NSx = ZL.nested_setup(src_out; R_N=R_T, w=wn, h_top=1e30, t=lay.t, l_max=spec.l_max, mean_psi=mpsi)
            vr = ZL.nested_valid_range(NSx)
            log_(@sprintf("  validity: w = %.4g (R_S = %.4g): D_max = %.4f (D_start %.4f, D(z_end) = %.4f)", wn, R_T + wn, vr.Dmax, D_start, D_end))
            (!isnan(vr.Dmax) && vr.Dmax >= D_end) && break
            R_T + 1.2 * wn + lay.t > 0.3 * L && (@warn "shell cannot grow further (cap 0.3 L)"; break)
            wn *= 1.2
        end
        if wn <= w * (1 + 1e-9)
            NS = ZL.nested_setup(src_out; R_N=R_T, w, h_top=lay.h_top, t=lay.t, l_max=spec.l_max, mean_psi=mpsi)       # errors here if a coarse cell is left in zone S
            break
        end
        log_(@sprintf("w grows %.4g -> %.4g: the zone-S radius changed, MUSIC region re-sized", w, wn))
        w = wn
        itw == 6 && error("w did not converge")
    end
    vr = ZL.nested_valid_range(NS)
    r_tau2 = nested_rtau ? rN_nested_src(src_in)[1] : rN_of(q_ref)[1]
    log_(@sprintf("r_τ at the actual q_ref: %.4f Mpc/h (planned %.4f; ratio %.3f)", r_tau2, R_N, r_tau2 / R_N))
    (isnan(r_tau2) || r_tau2 <= R_N * 1.15) || @warn "r_τ at q_ref exceeds the planned R_N by >15% — the criterion region is larger than planned" r_tau2 R_N
    h_top = lay.h_top; tt = lay.t
    log_(@sprintf("zone S: w = %.4g, R_S = %.4g, h_top = %.4e, t = %.4e, per-level zone-S elements %s; valid to D_max = %.4f", w, lay.R_S, h_top, tt, string(NS.info.per_level_S), vr.Dmax))
    # hybrid particles (inside run), frame-relative
    ic = ZL.hybrid_particles(src_in, R_T; a0, Omega_m=Ωm)
    levs = sort(unique(ic.level))
    log_(@sprintf("hybrid particles: %d (R_T = %.4f): %s; total volume %.6g (ball %.6g)", length(ic.V), R_T,
                  join([@sprintf("level %d: %d (m = %.3g)", l, count(==(l), ic.level), (L / 2^l)^3) for l in reverse(levs)], ", "), sum(ic.V), 4π / 3 * R_T^3))
    D_run = min(D_end, 0.9 * vr.Dmax)
    (isnan(D_run) || D_run < 1.1 * D_start) && error("the table is valid only up to D_max = $(vr.Dmax) < 1.1 D_start: the requested region/z_end is not representable with this shell")
    D_run < D_end && @warn "table valid only to D_max; the run is cut short" D_run D_end
    t1 = time()
    tab = ZL.generate_table_nested(NS; N_t=16, Drange=:auto, D_end=D_run, D_start=0.8 * D_start, device=:gpu, Omega_m=Ωm, filter_kc=kc, filter_n=spec.filter_n, rel_frame=true,
                                   cosmology=Dict("box_size" => L, "Omega_m" => Ωm, "Omega_b" => c.Omega_b, "H0" => c.H0, "sigma_8" => c.sigma_8, "n_s" => c.n_s, "z_start" => spec.zstart),
                                   provenance=Dict("panphasia_descriptor" => spec.descriptor, "music2_config_outside" => slurp(joinpath(workdir, "music_outside_2lpt", "music.conf")),
                                                   "music2_config_inside" => slurp(joinpath(workdir, "music_inside_2lpt", "music.conf")), "spec_name" => spec.name))
    tab.criterion["q_ref_level"] = origin.level; tab.criterion["q_ref_idx2"] = join(string.(origin.idx2), ",")       # exact (Int128) origin of q_c
    table_path = joinpath(workdir, "table.h5"); ZL.write_table(table_path, tab)
    chk = HDF5.h5open(f -> read(HDF5.attributes(f)["checksum"]), table_path, "r")
    log_(@sprintf("table: %.1f s, D in [%.4f, %.4f], l_max %d, shell %d elements (levels %s), frame-relative, checksum %s", time() - t1, tab.domain[1], tab.domain[2], tab.l_max, length(tab.shell.V), string(tab.level_sizes), chk))
    ic_path = joinpath(workdir, "ics.h5")
    ZL.write_deep_zoom_ics(ic_path, ic; attrs=Dict("R_N" => R_N, "R_T" => R_T, "levelmax" => lay.lmax, "spec" => spec.name, "descriptor" => spec.descriptor), origin)
    # BlockAMR run configuration
    NB = lay.NB; Ldom = lay.L_dom
    a_run = exp(ZL._lna_of_D(D_run, Ωm)); as = collect(exp.(range(log(a0), log(a_run), length=n_steps + 1)))
    run_cfg = Dict{String,Any}("name" => spec.name, "table" => table_path, "ics" => ic_path, "Omega_m" => Ωm, "NB" => NB, "L" => Ldom, "h_top" => h_top, "mode" => "frame",
                               "gradient" => "native", "amr_levels" => spec.n_amr, "n_amr" => spec.n_amr, "l_top" => lay.l_top, "levelmax" => lay.lmax, "dx_fine" => lay.dx_fine, "E_f" => lay.E_f,
                               "music_padding" => lay.padding, "R_ref" => 0.5 * R_N, "frame" => "relative", "a_start" => a0, "a_end" => a_run, "n_steps" => n_steps, "z_end_requested" => spec.z_end,
                               "z_end_valid" => 1 / a_run - 1, "R_N" => R_N, "R_T" => R_T, "R_S" => lay.R_S, "t" => tt, "backend" => "cuda")
    open(joinpath(workdir, "run.toml"), "w") do io; TOML.print(io, run_cfg); end
    # provenance
    pv = Dict{String,Any}("spec" => Dict{String,Any}(string(f) => tomlify(getfield(spec, f)) for f in fieldnames(typeof(spec))),
                          "created" => string(Dates.now()), "driver" => "ZoomLPT P6a prepare_deep_zoom", "music_lib" => MUSIC_LIB_DEEP,
                          "region" => Dict("R_N" => R_N, "R_T" => R_T, "w" => w, "levelmax" => lay.lmax, "q_ref" => q_ref, "q_requested" => qc0, "domain_shift" => collect(sh), "r_tau_at_q_ref" => r_tau2,
                                           "q_ref_level" => origin.level, "q_ref_idx2" => join(string.(origin.idx2), ","), "layout" => Dict{String,Any}(string(k) => (v isa AbstractVector ? collect(v) : v) for (k, v) in pairs(lay) if k != :G),
                                           "D_plus_start_inside" => Din, "D_plus_start_outside" => Dout, "growth_D_start" => D_start, "D_end" => D_end, "D_run_end" => D_run, "D_max_valid" => vr.Dmax,
                                           "filter_kc" => kc, "sigma8_outside" => sig_out, "h_top" => h_top, "t" => tt, "mean_psi" => vec(mpsi)),
                          "table" => Dict("path" => table_path, "checksum" => chk), "ics" => Dict("path" => ic_path, "n" => length(ic.V), "sumV" => sum(ic.V)),
                          "run_config" => run_cfg, "psi_provider" => string(provider), "workdir" => workdir, "elapsed_s" => time() - t00)
    for nm in keys(paths)
        d = joinpath(workdir, "music_" * nm)
        pv["music_" * nm] = Dict("conf" => slurp(joinpath(d, "music.conf")), "log_head" => join(first(split(slurp(joinpath(d, "music.conf_log.txt")), '\n'), 60), "\n"),
                                 "build_info" => slurp(joinpath(d, "build_info.txt")), "ic_sha256" => bytes2hex(open(sha256, joinpath(d, "ic.hdf5"))))
    end
    for nm in ("inside_2lpt", "outside_2lpt")
        d = joinpath(workdir, "music_" * nm)
        isdir(d) && (pv["music_" * nm] = Dict("conf" => slurp(joinpath(d, "music.conf")), "log_head" => join(first(split(slurp(joinpath(d, "music.conf_log.txt")), '\n'), 60), "\n"),
                                              "build_info" => slurp(joinpath(d, "build_info.txt")), "ic_sha256" => bytes2hex(open(sha256, joinpath(d, "ic.hdf5")))))
    end
    open(joinpath(workdir, "provenance.toml"), "w") do io; TOML.print(io, pv) do x; x isa Symbol ? string(x) : x isa Nothing ? "none" : string(x); end; end
    log_(@sprintf("done in %.1f s: %s", time() - t00, workdir))
    return (; status=:ok, workdir, run_cfg, R_N, R_T, lay, q_ref, origin, ic, tab, NS, vr)
end
