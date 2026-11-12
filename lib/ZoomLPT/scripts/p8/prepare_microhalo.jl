# P8 item 2: prepare the P4b microhalo zoom (z_start = 1000 -> 30), following P5/P6a driver structure with the P8 pieces:
#   CLASS z=1000 CDM transfer x WIMP cutoff (microhalo_tf.jl), A_s-analytic sigma_8, ODE growth law (rank 2, dynamically consistent), smooth-baryon mode, radiation-aware E(a).
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen prepare_microhalo.jl <workdir> [n_amr=3] [fine_cells_per_RL cap...]
using ZoomLPT, CUDA, FFTW, HDF5, TOML, Printf, Statistics, LinearAlgebra, DelimitedFiles
const ZL = ZoomLPT
include(joinpath(@__DIR__, "common8.jl")); include(joinpath(@__DIR__, "load.jl"))
wd = ARGS[1]; mkpath(wd); n_amr = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 3
lmax = parse(Int, get(ENV, "LMAX", "34")); NSTEPS = parse(Int, get(ENV, "NSTEPS", "400")); z_end = 30.0; tau = 0.4; shell_factor = 2.0; w_factor = parse(Float64, get(ENV, "WFAC", "0.64"))
logf = open(joinpath(wd, "driver.log"), "a"); lg(args...) = (s = string(args...); println(s); println(logf, s); flush(logf))
t00 = time()
tf_in = joinpath(P8ROOT, "tf", "tf_cdm_z1000_m100_T30.txt"); sigA = parse(Float64, strip(read(joinpath(P8ROOT, "tf", "sigmaA_z1000.txt"), String)))
Din = ZL.lcdm_growth_ratio(1000.0; Om=C8.Omega_m); s8_in = sigA / Din
tg = h5open(joinpath(P8ROOT, "target", "target.h5")) do h; (; center=read(h["center"]), nu=read(h["nsigma"])[end], env=read(h["env_nsigma_1Mpc"]), RL=read(HDF5.attributes(h)["R_L"]), sigRL=read(HDF5.attributes(h)["sigma_RL"])); end
qc0 = tg.center; RL = tg.RL; L = BOX8; levelmin = 7; a0 = 1 / 1001; a_end = 1 / (1 + z_end)
lg("== prepare_microhalo ", wd, "\ntarget ", qc0, ": nu(R_L) = ", tg.nu, " sigma, env ", tg.env, " sigma; R_L = ", RL, " ; lmax ", lmax, " dx_fine = ", L / 2.0^lmax, " = R_L/", RL / (L / 2.0^lmax), " ; n_amr ", n_amr)
# ---------------- outside (filtered) transfer: T x supergaussian(k/kc), sigma_8 from A_s analytically
A = readdlm(tf_in; comments=true, comment_char='#'); kt = A[:, 1]; Tt = A[:, 7] .* kt .^ 2
kNyq = π * 2^levelmin / L; kc = 0.5 * kNyq; nsg = 6.0
Wsg(k) = exp(-(k / kc)^nsg)
Tout = max.(Tt .* Wsg.(kt), 1e-30 .* Tt)
sig_of(T) = sqrt(sum(0.5 * (Δ_R(kt[i]) * T[i]^2 * W_th(8kt[i])^2 + Δ_R(kt[i+1]) * T[i+1]^2 * W_th(8kt[i+1])^2) * log(kt[i+1] / kt[i]) for i in 1:length(kt)-1))
tf_out = joinpath(wd, "tf_outside.txt"); s8_out = sig_of(Tout) / Din
open(tf_out, "w") do io
    println(io, "# P8 outside camb_file: inside table x exp(-(k/kc)^6), kc = $kc h/Mpc")
    for i in eachindex(kt); @printf(io, "%.12e %.12e %.12e 1 1 1 %.12e 1 1 1 1 1 1\n", kt[i], Tout[i] / kt[i]^2, Tout[i] / kt[i]^2, Tout[i] / kt[i]^2); end
end
lg(@sprintf("transfer: inside %s sigma_8conf %.6f (sigma_A %.6e / D+ %.7f); outside k_c %.4f h/Mpc, sigma_8conf %.6f", basename(tf_in), s8_in, sigA, Din, kc, s8_out))
# ---------------- growth law (ODE, rank 2) and LawTime
bg, lt = load_lin(; zstart=1000.0, kmax_ext=1e8)
alaw_end = 1 / (1 + 25.0)
law = ode_law(lt, :c; kband=(exp(lt.lnk[:c][1]) * 1.0001, 1e8), arange=(exp(lt.lna[1]), alaw_end), nodes=600, scale=Din)
kref = 1e6
LT = LawTime(law, bg; order2=true, kref)
Dend_k(k) = sum(lin_c(law, a_end) .* lin_B(law, k))
lg(@sprintf("law: ODE rank 2 over k in [%.3g, %.3g], z 1000 -> 25; g(z=30)/g(z_start) at k=1e6: %.4f (CLASS-ext: %.4f), vs CLASS err %.2e ; D_eff(kref=%g): a0 %.5e -> z=30 %.5e (x%.2f)", exp(law.lnk[1]), exp(law.lnk[end]), Dend_k(1e6) / Din,
    lin_T(lt, :c, 1e6, a_end) / lin_T(lt, :c, 1e6, a0), law.err, kref, ZL.lt_D(LT, a0), ZL.lt_D(LT, a_end), ZL.lt_D(LT, a_end) / ZL.lt_D(LT, a0)))
Dtau = Dend_k(1e6)         # growth at the microhalo scale for the tau criterion (delta_hat has D = 1 meaning "delta/Din")
# ---------------- MUSIC helpers
cfg_fp(lay) = @sprintf("pad=%d lmax=%d ext=%.17g ctr=%s", lay.padding, lay.lmax, lay.ref_extent, string(Tuple(qc0 ./ L)))
function music_job(name, tf, s8; lmax_, ext, padding)
    d = joinpath(wd, "music_" * name); fp = joinpath(d, "layout.txt"); fing = @sprintf("pad=%d lmax=%d ext=%.17g ctr=%s", padding, lmax_, ext, string(Tuple(qc0 ./ L)))
    stale = !(isfile(fp) && read(fp, String) == fing); t0 = time()
    out = run_music8(music_conf8(d; levelmax=lmax_, tf, sigma8=s8, ref_center=Tuple(qc0 ./ L), ref_extent=(ext, ext, ext), padding); force=stale)
    write(fp, fing); lg(@sprintf("MUSIC %-14s %.1f s%s", name, time() - t0, stale ? "" : " (cached)"))
    m = ZL.read_music_generic(out; boxlength=L, shift=ZL.music_domain_shift(joinpath(d, "music.conf_log.txt")), fields=(:delta,))
    D_ = ZL.music_dplus_start(joinpath(d, "music.conf_log.txt")); abs(D_ / Din - 1) < 2e-4 || error("D+ mismatch $D_ vs $Din")
    return m
end
# ---------------- spec for the layout machinery
spec = ZL.DeepZoomSpec(; name="microhalo_P4b", descriptor=DESC_MICROHALO, boxlength=L, zstart=1000.0, cosmology=(; Omega_m=C8.Omega_m, Omega_L=C8.Omega_L, Omega_b=C8.Omega_b, H0=C8.H0, sigma_8=s8_in, n_s=C8.n_s),
                       levelmin, target=(; centre=Tuple(qc0), R_L=RL), z_end, tau, shell_factor, w_factor, levelmax=lmax, n_amr, rtau_source=:nested, fine_pad_cells=8.0)
# ---------------- r_tau pre-pass on the embedded field (nested cells)
function rN_nested(src0)
    radii = exp.(range(log(2 * src0.level_dx[end]), log(1e-3), length=200))
    y = Dtau .* ZL.tophat_profile(src0.qrel, src0.delta, src0.V, radii)
    return ZL.crossing_radius(radii, y, tau; rstart=radii[1]), radii, y
end
R_guess = parse(Float64, get(ENV, "RGUESS", "6e-6")); rt = NaN; radii0 = Float64[]; y0 = Float64[]
for it in (haskey(ENV, "RN_FORCE") ? (1:0) : (1:4))
    dxf = L / 2.0^lmax; E0 = 1.8 * R_guess + 8 * dxf
    m0 = music_job("rtau", tf_in, s8_in; lmax_=lmax, ext=2 * E0 / L, padding=12)
    q0 = collect(ZL.music_level_center(m0, m0.levelmax; near=qc0))
    dummy = ld -> (zeros(ld.n..., 3), nothing, zeros(3), zeros(3))
    src0 = ZL.nested_sources(m0, nothing; q_ref=q0, D=Din, provider=dummy, origin=ZL.lattice_origin(m0, m0.levelmax))
    global rt, radii0, y0 = rN_nested(src0)
    lg(@sprintf("r_tau pre-pass %d: R_guess %.3e, E0 %.3e -> r_tau = %.4e (= %.2f R_L); D_eff(z=30, k=1e6)/Din = %.3f", it, R_guess, E0, rt, rt / RL, Dtau / Din))
    (isnan(rt) || rt > 0.8 * E0) || break
    global R_guess = isnan(rt) ? 1.5 * R_guess : 1.4 * rt
    (it == 4) && error("r_tau pre-pass did not converge")
end
if haskey(ENV, "RN_FORCE"); global rt = parse(Float64, ENV["RN_FORCE"]) * RL; lg(@sprintf("RN_FORCE: R_N = %.1f R_L = %.4e (the tau = 0.4 region is ~1e4 R_L: see report)", rt / RL, rt)); end
R_N = rt; R_T = shell_factor * R_N; w = w_factor * R_T
lg(@sprintf("region: tau = %.2f at z_end = %g -> r_tau = %.4e h^-1Mpc = %.2f R_L = %.2f pc/h ; R_N = %.4e, R_T = %.4e", tau, z_end, rt, rt / RL, rt * 1e6, R_N, R_T))
# ---------------- layout + zone-S width loop (as the P6a driver)
mkprov(f, o) = ZL.DeepDisp.deepdisp_provider(; order=o, filter=f)
for itw in 1:6
    global lay = ZL.deep_zoom_layout(spec, R_N, w)
    lg(@sprintf("layout %d: w = %.4g (R_S = %.4g), l_max %d, l_top %d (h_top %.4e = %g dx_fine), n_amr %d, E_f = %.4g (%.0f dx), MUSIC padding %d, NB %d (L_dom %.4g), fine cells %.3g",
                itw, w, lay.R_S, lay.lmax, lay.l_top, lay.h_top, lay.h_top / lay.dx_fine, lay.n_amr, lay.E_f, lay.E_f / lay.dx_fine, lay.padding, lay.NB, lay.L_dom, lay.n_fine_cells))
    lay.n_fine_cells > 6e7 && error("the fine region would have $(lay.n_fine_cells) cells; reduce n_amr/resolution")
    global in1 = music_job("inside", tf_in, s8_in; lmax_=lay.lmax, ext=lay.ref_extent, padding=lay.padding)
    global out1 = music_job("outside", tf_out, s8_out; lmax_=lay.lmax, ext=lay.ref_extent, padding=lay.padding)
    for (a, b) in zip(in1.levels, out1.levels); (a.start == b.start && a.n == b.n) || error("inside/outside layouts differ at level $(a.level)"); end
    global q_ref = collect(ZL.music_level_center(in1, in1.levelmax; near=qc0)); global origin = ZL.lattice_origin(in1, in1.levelmax)
    Gact = fill(Inf, length(in1.levels))
    for (il, lev) in enumerate(in1.levels)
        lev.level == in1.levelmin && continue
        st = ZL.music_true_start(in1, lev.level); dxl = L / 2.0^lev.level
        cl = [Float64(origin.idx2[a]) / 2.0^(origin.level - lev.level + 1) for a in 1:3]
        Gact[il] = minimum(min(cl[a] - st[a], st[a] + lev.n[a] - cl[a]) for a in 1:3) * dxl
    end
    rc = ZL.deep_rules_check(spec, lay.lmax; padding=lay.padding, G=Gact, l_top=lay.l_top, Rcov=lay.Rcov, R_T)
    lg(@sprintf("P1d rules: root %d^3, padding %d, used/inscribed outside level %d %.3f, inside level %d %.3f", 2^levelmin, lay.padding, lay.l_top, rc.r_top, rc.l_in, rc.r_in))
    lg(@sprintf("finest patch centre offset from the target: %s h^-1Mpc = %.2f finest cells", string(round.(q_ref .- qc0, sigdigits=3)), maximum(abs, q_ref .- qc0) / lay.dx_fine))
    tprov = @elapsed begin
        global src_in = ZL.nested_sources_law(in1, in1; q_ref, D=Din, law, make_provider=mkprov, origin)
        global src_out = ZL.nested_sources_law(out1, out1; q_ref, D=Din, law, make_provider=mkprov, origin)
    end
    lg(@sprintf("DeepDisp providers (2 growth components + 2LPT, inside + outside): %.1f s; %d / %d cells; tiling err %.1e", tprov, length(src_in), length(src_out), ZL.nested_check_tiling(src_in)))
    global mpsi = ZL.nested_mean_psi(src_in, R_T)
    wn = w; vr_ = nothing
    for g in 1:16
        NSx = ZL.nested_setup(src_out; R_N=R_T, w=wn, h_top=1e30, t=lay.t, l_max=24, mean_psi=mpsi, law=LT)
        vr_ = ZL.nested_valid_range(NSx; Dgrid=range(LT.D[1], LT.D[end]; length=120))
        lg(@sprintf("  validity: w = %.4g (R_S = %.4g): D_max = %.5f (D_start %.5f, D(z_end) = %.5f)", wn, R_T + wn, vr_.Dmax, LT.D[1], ZL.lt_D(LT, a_end)))
        (!isnan(vr_.Dmax) && vr_.Dmax >= ZL.lt_D(LT, a_end)) && break
        R_T + 1.2 * wn + lay.t > 0.3 * L && (@warn "shell cannot grow further"; break)
        wn *= 1.2
    end
    if wn <= w * (1 + 1e-9)
        global NS = ZL.nested_setup(src_out; R_N=R_T, w, h_top=lay.h_top, t=lay.t, l_max=24, mean_psi=mpsi, law=LT); global vr = vr_
        break
    end
    lg(@sprintf("w grows %.4g -> %.4g: MUSIC region re-sized", w, wn)); global w = wn
    itw == 6 && error("w did not converge")
end
D_end = ZL.lt_D(LT, a_end); D_run = min(D_end, 0.9 * vr.Dmax)
lg(@sprintf("zone S: w = %.4g, R_S = %.4g, h_top = %.4e, t = %.4e ; valid to D_max = %.5f ; D(z_end) = %.5f -> D_run = %.5f (z = %.2f)", w, lay.R_S, lay.h_top, lay.t, vr.Dmax, D_end, D_run, 1 / ZL.lt_a(LT, D_run) - 1))
D_run < 1.1 * LT.D[1] && error("table valid only to D_max < 1.1 D_start")
ic = ZL.hybrid_particles(src_in, R_T; a0, Omega_m=C8.Omega_m, law=LT)
levs = sort(unique(ic.level))
lg(@sprintf("hybrid particles: %d (R_T = %.4e): %s ; frame x_c0_rel %s |p_f0| %.3e", length(ic.V), R_T, join([@sprintf("level %d: %d", l, count(==(l), ic.level)) for l in reverse(levs)], ", "), string(round.(ic.x_c0_rel, sigdigits=4)), norm(ic.p_f0)))
t1 = time()
tab = ZL.generate_table_nested(NS; N_t=24, Drange=(LT.D[1] * 0.97, D_run), device=:gpu, Omega_m=C8.Omega_m, filter_kc=kc, filter_n=nsg, rel_frame=true,
                               cosmology=Dict("box_size" => L, "Omega_m" => C8.Omega_m, "Omega_b" => C8.Omega_b, "H0" => C8.H0, "sigma_8" => s8_in, "n_s" => C8.n_s, "z_start" => 1000.0),
                               provenance=Dict("panphasia_descriptor" => DESC_MICROHALO, "p8" => "microhalo P4b: ODE growth law rank 2, CLASS z=1000 CDM x WIMP cutoff", "target_nu" => tg.nu), growth=ZL.law_dict(LT, law))
tab.criterion["q_ref_level"] = origin.level; tab.criterion["q_ref_idx2"] = join(string.(origin.idx2), ",")
tp = joinpath(wd, "table.h5"); ZL.write_table(tp, tab)
lg(@sprintf("table %.1f s: D in [%.5f, %.5f], shell %d elements (orders %d)", time() - t1, tab.domain[1], tab.domain[2], length(tab.shell.V), tab.lpt_order))
ip = joinpath(wd, "ics.h5"); ZL.write_deep_zoom_ics(ip, ic; attrs=Dict("R_N" => R_N, "R_T" => R_T, "levelmax" => lay.lmax, "spec" => "microhalo_P4b", "descriptor" => DESC_MICROHALO), origin)
a_run = ZL.lt_a(LT, D_run)
cfg = Dict{String,Any}("name" => "microhalo_P4b", "table" => tp, "ics" => ip, "Omega_m" => C8.Omega_m, "NB" => lay.NB, "L" => lay.L_dom, "h_top" => lay.h_top, "mode" => "frame", "gradient" => "native",
                       "amr_levels" => n_amr, "n_amr" => n_amr, "l_top" => lay.l_top, "levelmax" => lay.lmax, "dx_fine" => lay.dx_fine, "E_f" => lay.E_f, "music_padding" => lay.padding, "R_ref" => 0.5 * R_N,
                       "frame" => "relative", "a_start" => a0, "a_end" => a_run, "n_steps" => NSTEPS, "z_end_requested" => z_end, "z_end_valid" => 1 / a_run - 1, "R_N" => R_N, "R_T" => R_T, "R_S" => lay.R_S,
                       "t" => lay.t, "R_L" => RL, "backend" => "cuda", "target_centre" => qc0, "target_nu" => tg.nu)
open(joinpath(wd, "run.toml"), "w") do io; TOML.print(io, cfg); end
lg(@sprintf("done in %.1f s", time() - t00))
