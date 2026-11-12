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
    dp = joinpath(workdir, "music_parent"); lp = spec.parent_level
    run_music_job(dp; spec, levelmin=lp, levelmax=lp, lpt2=false, ref_center=(0.5, 0.5, 0.5), ref_extent=(0.2, 0.2, 0.2), transfer_file=tf_in, sigma_8=c.sigma_8, force)
    # parent is unigrid: levelmin := lp; MUSIC wants levelmin ≤ levelmax, so the job above used spec.levelmin..lp unless lp == levelmin: read the top level (unigrid-like) below
    mp = ZL.read_music_generic(joinpath(dp, "ic.hdf5"); boxlength=L, shift=ZL.music_domain_shift(joinpath(dp, "music.conf_log.txt")), fields=(:delta,))
    Dm = ZL.music_dplus_start(joinpath(dp, "music.conf_log.txt"))
    log_(@sprintf("parent run: levels %d..%d, D+_start(MUSIC) = %.7f vs growth_D = %.7f (rel %.1e)", mp.levelmin, mp.levelmax, Dm, D_start, Dm / D_start - 1))
    lev = ZL.music_level(mp, lp); lev.n == (2^lp, 2^lp, 2^lp) || error("parent level $lp is not full-box; use parent_level = levelmax of a unigrid parent")
    δp = ZL.music_unshift(mp, lp, ZL.music_delta(lev, Dm))
    if haskey(spec.target, :centre)
        qc0 = collect(Float64.(spec.target.centre)); RL = haskey(spec.target, :mass) ? Rlag(spec.target.mass, Ωm) : NaN
        log_("target: centre ", qc0)
    else
        RL = Rlag(spec.target.mass, Ωm); Rsel = max(RL, 2 * L / 2^lp)
        q0, dmax = select_peak(δp, L, Rsel)
        qc0 = collect(q0)
        log_(@sprintf("target: M = %.3g Msun/h, R_L = %.4f Mpc/h, top-hat(%.3f) peak δ_lin(z=0) = %.3f at %s", spec.target.mass, RL, Rsel, dmax, string(round.(qc0, digits=4))))
    end
    function rN_of(qc)
        rmax = min(0.3L, 25.0)
        qr, dd, VV = cells_near(δp, L, qc, rmax)
        radii = exp.(range(log(max(0.5 * (isnan(RL) ? 0.5 : RL), 3 * L / 2^lp)), log(rmax * 0.95), length=200))
        y = D_end .* ZL.tophat_profile(qr, dd, VV, radii)
        rt = ZL.crossing_radius(radii, y, spec.tau; rstart=radii[1])
        return rt, radii, y
    end
    rt, radii, y = rN_of(qc0)
    R_N = spec.R_N !== nothing ? spec.R_N : rt
    isnan(R_N) && error("r_τ not found: D(z_end)·δ̄(<r) never crosses τ = $(spec.tau) (profile at first radius $(y[1]); the target does not collapse by z_end?)")
    lv = ZL.deep_zoom_levels(spec, R_N)
    log_(@sprintf("region: τ = %.2f, D(z_end = %g) = %.5f -> r_τ = %.4f Mpc/h (%.2f R_L); R_N = %.4f, R_T = %.4f, w = %.4f, levelmax = %d (dx_fine %.4e), finest patch extent %.5f of the box",
                  spec.tau, spec.z_end, D_end, rt, rt / RL, R_N, lv.R_T, lv.w, lv.levelmax, lv.dx_fine, lv.ref_extent))
    # --- MUSIC nested runs (inside: full T; outside: T·W)
    center = Tuple(qc0 ./ L); ext = (lv.ref_extent, lv.ref_extent, lv.ref_extent)
    jobs = [("inside_1lpt", false, tf_in, c.sigma_8), ("inside_2lpt", true, tf_in, c.sigma_8), ("outside_1lpt", false, tf_out, sig_out), ("outside_2lpt", true, tf_out, sig_out)]
    dry_run && (jobs = jobs[[1, 3]])
    paths = Dict{String,String}()
    # MUSIC does not centre the finest patch exactly on ref_center: run the inside 1LPT job, read the actual centre, re-centre once, then run the rest
    for it in 1:2
        d1 = joinpath(workdir, "music_inside_1lpt")
        run_music_job(d1; spec, levelmax=lv.levelmax, lpt2=false, ref_center=center, ref_extent=ext, transfer_file=tf_in, sigma_8=c.sigma_8, force=force || it == 2)
        m_ = ZL.read_music_generic(joinpath(d1, "ic.hdf5"); boxlength=L, shift=ZL.music_domain_shift(joinpath(d1, "music.conf_log.txt")), fields=(:delta,))
        cc = collect(ZL.music_level_center(m_, m_.levelmax; near=qc0)); lf = ZL.music_level(m_, m_.levelmax)
        off = cc .- qc0
        half = [lf.n[a] * L / 2^m_.levelmax / 2 for a in 1:3]
        log_(@sprintf("finest patch centre %s (requested %s, offset %s), half-extent %s", string(round.(cc, digits=5)), string(round.(qc0, digits=5)), string(round.(off, digits=4)), string(round.(half, digits=4))))
        (it == 1 && maximum(abs, off) > 0.25 * L / 2^spec.levelmin) || break      # offsets of ~1 finest cell are MUSIC's grid quantisation; only systematic coarse-cell offsets are corrected
        center = Tuple((qc0 .- off) ./ L)
        log_("re-centring ref_center -> ", center)
        force = force   # second iteration forces the rerun of the inside job only
    end
    for (nm, l2, tf, sg) in jobs
        t0 = time()
        paths[nm] = run_music_job(joinpath(workdir, "music_" * nm); spec, levelmax=lv.levelmax, lpt2=l2, ref_center=center, ref_extent=ext, transfer_file=tf, sigma_8=sg, force=force || (nm != "inside_1lpt" && !isfile(joinpath(workdir, "music_" * nm, "ic.hdf5"))) )
        log_(@sprintf("MUSIC %-13s %.1f s", nm, time() - t0))
    end
    rd(nm) = begin
        d = joinpath(workdir, "music_" * nm)
        sh = ZL.music_domain_shift(joinpath(d, "music.conf_log.txt"))
        # δ always; displacements only if the MUSIC provider is going to be used (levelmax ≤ 25: the dx/dy/dz datasets of deep runs are noise but harmless to skip)
        fl = lv.levelmax <= 25 ? (:delta, :dx, :dy, :dz) : (:delta,)
        ZL.read_music_generic(joinpath(d, "ic.hdf5"); boxlength=L, shift=sh, fields=fl), sh, ZL.music_dplus_start(joinpath(d, "music.conf_log.txt"))
    end
    in1, sh, Din = rd("inside_1lpt"); out1, sh2, Dout = rd("outside_1lpt")
    sh == sh2 || error("inside and outside domain shifts differ: $sh vs $sh2")
    for (a, b) in zip(in1.levels, out1.levels)
        (a.start == b.start && a.n == b.n) || error("inside and outside runs have different level-$(a.level) layouts (the region must be identical)")
    end
    q_ref = collect(ZL.music_level_center(in1, in1.levelmax; near=qc0))
    log_("domain shift ", sh, "; q_ref (centre of the finest patch) = ", q_ref, " (requested ", qc0, ")")
    # provider decision (the clear error beyond level 25)
    provider = spec.psi_provider === :auto ? :music : spec.psi_provider
    if provider === :music && lv.levelmax > 25
        msg = try
            ZL.nested_sources(in1, nothing; q_ref, D=Din, provider=:music); "no error?!"
        catch e
            sprint(showerror, e)
        end
        log_("DRY-RUN / provider check: ", msg)
        if dry_run
            return (; status=:provider_refused, message=msg, workdir, R_N, lv, q_ref)
        end
        error(msg)
    end
    dry_run && return (; status=:dry_ok, workdir, R_N, lv, q_ref)
    in2, _, _ = rd("inside_2lpt"); out2, _, _ = rd("outside_2lpt")
    src_in = ZL.nested_sources(in1, in2; q_ref, D=Din, provider)
    src_out = ZL.nested_sources(out1, out2; q_ref, D=Dout, provider)
    log_(@sprintf("sources: inside %d cells, outside %d cells, tiling err %.1e / %.1e; levels %s", length(src_in), length(src_out), ZL.nested_check_tiling(src_in), ZL.nested_check_tiling(src_out), string(src_in.levels)))
    # re-evaluate the local criterion at the ACTUAL centre of the finest patch (MUSIC quantises the region)
    rt2, _, _ = rN_of(q_ref)
    log_(@sprintf("r_τ at the actual q_ref: %.4f Mpc/h (planned %.4f; ratio %.3f)", rt2, R_N, rt2 / R_N))
    (isnan(rt2) || rt2 <= R_N * 1.15) || @warn "r_τ at q_ref exceeds the planned R_N by >15% — the criterion region is larger than planned" rt2 R_N
    R_T = lv.R_T; w = lv.w
    # inside frame, hybrid particles
    mpsi = ZL.nested_mean_psi(src_in, R_T)
    ic = ZL.hybrid_particles(src_in, R_T; a0, Omega_m=Ωm)
    levs = sort(unique(ic.level))
    log_(@sprintf("hybrid particles: %d (R_T = %.4f): %s; total volume %.6g (ball %.6g)", length(ic.V), R_T,
                  join([@sprintf("level %d: %d (m = %.3g)", l, count(==(l), ic.level), (L / 2^l)^3) for l in reverse(levs)], ", "), sum(ic.V), 4π / 3 * R_T^3))
    # zone-S cell size -> topgrid; the shell width w grows (x1.2) until the multipole expansion stays valid up to D(z_end): R_valid(D) ≥ r_N(D)/0.7
    function hsel(hguess, w)
        h = hguess
        for _ in 1:4
            t = 4h
            hn = maximum(src_out.level_dx[Int(src_out.li[e])] for e in 1:length(src_out) if
                         ZL._cell_dmin(src_out.qrel[1, e], src_out.qrel[2, e], src_out.qrel[3, e], src_out.level_dx[Int(src_out.li[e])]) < R_T + w + t / 2 &&
                         sqrt(src_out.qrel[1, e]^2 + src_out.qrel[2, e]^2 + src_out.qrel[3, e]^2) >= R_T - 2 * h)
            hn == h && break
            h = hn
        end
        return h
    end
    local NS, vr, h_top, tt
    for itw in 1:12
        h_top = hsel(L / 2^(lv.levelmax - 2), w)
        tt = 4h_top
        NS = ZL.nested_setup(src_out; R_N=R_T, w, h_top, t=tt, l_max=spec.l_max, mean_psi=mpsi)
        vr = ZL.nested_valid_range(NS)
        log_(@sprintf("zone S try %d: w = %.4f (R_S = %.4f), h_top = %.4e, t = %.4e; valid to D_max = %.4f (D_start %.4f, D(z_end) = %.4f)", itw, w, R_T + w, h_top, tt, vr.Dmax, D_start, D_end))
        (!isnan(vr.Dmax) && vr.Dmax >= D_end) && break
        R_T + 1.2 * w + 4 * h_top > 0.3 * L && (@warn "shell cannot grow further (cap 0.3 L)"; break)
        w *= 1.2
    end
    D_run = min(D_end, 0.9 * vr.Dmax)
    (isnan(D_run) || D_run < 1.1 * D_start) && error("the table is valid only up to D_max = $(vr.Dmax) < 1.1 D_start: the requested region/z_end is not representable with this shell")
    D_run < D_end && @warn "table valid only to D_max; the run is cut short" D_run D_end
    t1 = time()
    tab = ZL.generate_table_nested(NS; N_t=16, Drange=:auto, D_end=D_run, D_start=0.8 * D_start, device=:gpu, Omega_m=Ωm, filter_kc=kc, filter_n=spec.filter_n,
                                   cosmology=Dict("box_size" => L, "Omega_m" => Ωm, "Omega_b" => c.Omega_b, "H0" => c.H0, "sigma_8" => c.sigma_8, "n_s" => c.n_s, "z_start" => spec.zstart),
                                   provenance=Dict("panphasia_descriptor" => spec.descriptor, "music2_config_outside" => slurp(joinpath(workdir, "music_outside_2lpt", "music.conf")),
                                                   "music2_config_inside" => slurp(joinpath(workdir, "music_inside_2lpt", "music.conf")), "spec_name" => spec.name))
    table_path = joinpath(workdir, "table.h5"); ZL.write_table(table_path, tab)
    chk = HDF5.h5open(f -> read(HDF5.attributes(f)["checksum"]), table_path, "r")
    log_(@sprintf("table: %.1f s, D in [%.4f, %.4f], l_max %d, shell %d elements (levels %s), checksum %s", time() - t1, tab.domain[1], tab.domain[2], tab.l_max, length(tab.shell.V), string(tab.level_sizes), chk))
    ic_path = joinpath(workdir, "ics.h5")
    ZL.write_deep_zoom_ics(ic_path, ic; attrs=Dict("R_N" => R_N, "R_T" => R_T, "levelmax" => lv.levelmax, "spec" => spec.name, "descriptor" => spec.descriptor))
    # BlockAMR run configuration
    NB0 = ceil(Int, 2.4 * (R_T + w + tt / 2) / h_top); NB = 16 * cld(NB0, 16); Ldom = NB * h_top
    a_run = exp(ZL._lna_of_D(D_run, Ωm)); as = collect(exp.(range(log(a0), log(a_run), length=n_steps + 1)))
    run_cfg = Dict{String,Any}("name" => spec.name, "table" => table_path, "ics" => ic_path, "Omega_m" => Ωm, "NB" => NB, "L" => Ldom, "h_top" => h_top, "mode" => "frame",
                               "gradient" => "native", "amr_levels" => 0, "a_start" => a0, "a_end" => a_run, "n_steps" => n_steps, "z_end_requested" => spec.z_end,
                               "z_end_valid" => 1 / a_run - 1, "R_N" => R_N, "R_T" => R_T, "R_S" => R_T + w, "t" => tt, "backend" => "cuda")
    open(joinpath(workdir, "run.toml"), "w") do io; TOML.print(io, run_cfg); end
    # provenance
    pv = Dict{String,Any}("spec" => Dict{String,Any}(string(f) => tomlify(getfield(spec, f)) for f in fieldnames(typeof(spec))),
                          "created" => string(Dates.now()), "driver" => "ZoomLPT P5 prepare_deep_zoom", "music_lib" => MUSIC_LIB_DEEP,
                          "region" => Dict("R_N" => R_N, "R_T" => R_T, "w" => w, "levelmax" => lv.levelmax, "q_ref" => q_ref, "q_requested" => qc0, "domain_shift" => collect(sh), "r_tau_at_q_ref" => rt2,
                                           "D_plus_start_inside" => Din, "D_plus_start_outside" => Dout, "growth_D_start" => D_start, "D_end" => D_end, "D_run_end" => D_run, "D_max_valid" => vr.Dmax,
                                           "filter_kc" => kc, "sigma8_outside" => sig_out, "h_top" => h_top, "t" => tt, "mean_psi" => vec(mpsi)),
                          "table" => Dict("path" => table_path, "checksum" => chk), "ics" => Dict("path" => ic_path, "n" => length(ic.V), "sumV" => sum(ic.V)),
                          "run_config" => run_cfg, "psi_provider" => provider === :music ? "music" : "function", "workdir" => workdir, "elapsed_s" => time() - t00)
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
    return (; status=:ok, workdir, run_cfg, R_N, R_T, lv, q_ref, ic, tab, NS, vr)
end
