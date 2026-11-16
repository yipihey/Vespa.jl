# P16: prepare15.jl at particle level P16_LEVEL (default 26, 1.85 Msun) with the smallest allowed fine region R_f = P13_RF_KPC (2.6 R_L), J = P13_NTIERS (6), table valid past z_end.
# (P15 part 2: prepare14.jl for a LARGER fine region (R_f = P13_RF_KPC, 1.30 x the P13c/P14 value), everything else as P14 (R_T = 27.6 R_L from z_end = 15, 5 tiers, table D domain from D(a_start), law to z = 8, table valid to z = 10).
# New stage P13_STAGE=music: only the two MUSIC runs (inside, outside; CPU, cached by layout fingerprint) so that they can run while the GPU is busy; the later P13_STAGE=all reuses them.
#   P13_ZEND=15 P13_RF_KPC=59.08 P13_NTIERS=5 P13_RT_RL=33 P14_ZRUN=10 P14_ZLAW=8 JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 16 --project=lib/ZoomLPT/scripts/p10 prepare15.jl <workdir> <target.toml>
# P14 part A/B: re-generate the P13c outside table (same MUSIC runs, same cached DeepDisp sources, same layout and particles) with
#  (a) the table's D domain starting EXACTLY at D(a_start) (P13c used 0.97 D0, where the law is clamped: a kink in alm(D) that the Chebyshev interpolant turns into +-4e-4 wiggles of the l = 1 force near a_start),
#  (b) the growth law extended to P14_ZLAW (default 8) so the run can go to P14_ZRUN (default 10); the layout (R_T from z_end = P13_ZEND = 15, tiers, particles) is the P13c one,
#  (c) logging of the inside/outside zone-N mean displacements (the filtered-vs-unfiltered frame question).
# env: P13_ZEND=15 P13_RF_KPC=45.44510674286004 P13_NTIERS=5 P13_RT_RL=33 (the P13c settings), P14_ZRUN (10), P14_ZLAW (8), P14_DSTART (1.0), P14_NT (32)
# P13c task 3: preparation of the zoom ICs for the SELECTED 3-sigma 1e6 Msun target (target13c.toml), all-matter DM-only law, z_start = 200.  Adapted from p13b/prepare13.jl; changes:
#  - R_f from P13_RF_KPC (1.2 max(3 R_L, p99 of the predicted infall |q|)); R_T from the LAST downward crossing of y(r) = D_eff(k = 2.5/r, z_end) dbar(<r) through tau (the profile is non-monotonic), D_eff at the scale
#    of the sphere, not at the fine-grid Nyquist; the first crossing and the Nyquist-D variants are logged.
# Based on p12/prepare_p12.jl: MUSIC2-deep inside + outside (camb_file from the CLASS delta_m(z = 200), outside x exp(-(k/k_c)^6)), GPU DeepDisp (StreamFFT) for all levels, spherical tiers,
# the all-matter rank-2 ODE law (CLASS radiation-aware E(a), theta-based velocities), nested table, hybrid particles.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 16 --project=lib/ZoomLPT/scripts/p10 prepare13.jl <workdir> <placeholder_target.toml>
# env: P13_ZEND (17.5), P13_RF_RL (3), P13_RT_FACTOR (1.25), P13_LEVELMIN (9), P13_NTIERS, P13_STAGE (music|rtau|all)
using ZoomLPT, CUDA, StreamFFT, FFTW, HDF5, TOML, Printf, Statistics, LinearAlgebra, DelimitedFiles, Serialization
const ZL = ZoomLPT; const DD = ZL.DeepDisp
include(joinpath(@__DIR__, "..", "p13b", "common13.jl")); include(joinpath(@__DIR__, "..", "p13b", "lin13.jl")); include(joinpath(@__DIR__, "..", "p12", "tiered.jl"))
FFTW.set_num_threads(1); LinearAlgebra.BLAS.set_num_threads(16)
wd = ARGS[1]; mkpath(wd); mkpath(joinpath(wd, "cache")); tgt = TOML.parsefile(ARGS[2])
levelmin = parse(Int, get(ENV, "P13_LEVELMIN", "9")); RF_RL = parse(Float64, get(ENV, "P13_RF_RL", "3")); z_end = parse(Float64, get(ENV, "P13_ZEND", "17.5")); RTF = parse(Float64, get(ENV, "P13_RT_FACTOR", "1.25"))
stage = get(ENV, "P13_STAGE", "all"); z_run = parse(Float64, get(ENV, "P14_ZRUN", "10")); DSTART = parse(Float64, get(ENV, "P14_DSTART", "1.0")); NTAB = parse(Int, get(ENV, "P14_NT", "32")); tau = 0.4; w_factor = 0.64; USED = 0.7; NT = get(ENV, "P13_NTIERS", "")
logf = open(joinpath(wd, "driver.log"), "a"); lg(args...) = (s = string(args...); println(s); println(logf, s); flush(logf))
T0 = time(); tm = Dict{String,Float64}(); tic(name) = (tm[name] = time()); toc(name) = (dt = time() - tm[name]; lg(@sprintf("[time] %s: %.1f s", name, dt)); dt)
LEV = parse(Int, get(ENV, "P16_LEVEL", "26")); L = BOX13; a0 = 1 / (1 + ZSTART13); a_end = 1 / (1 + z_end); RL = tgt["R_L_hMpc"]; qc0 = Float64.(tgt["q_hMpc"])
Din = ZL.lcdm_growth_ratio(ZSTART13; Om=COSMO13.Omega_m)
lg("== prepare13 ", wd, " target q = ", qc0, " nu = ", tgt["nu_sigma"], " R_L = ", RL, " z_end = ", z_end)
# ---- transfer: CLASS delta_m(z=200) as a camb_file, outside = inside x supergaussian (as P12)
bg, lt = load_lin13(); kt = exp.(lt.lnk[:m]); nsg = 6.0
tfs = write_tfs13(wd, lt; levelmin); tf_in = tfs.tf_in; tf_out = tfs.tf_out; s8_in = tfs.s8_in; s8_out = tfs.s8_out; kc = tfs.kc; sigA = tfs.sigA
abs(tfs.Din / Din - 1) < 1e-12 || error("Din mismatch")
lg(@sprintf("transfer: sigma_8conf(z=200 amplitude) %.6e -> sigma_8 key inside %.6f (Din %.8f); outside k_c %.4e h/Mpc sigma_8 key %.6f ; CLASS kmax %.3e", sigA, s8_in, Din, kc, s8_out, kt[end]))
# ---- ALL-MATTER growth law (DM-only, all matter clusters; CLASS radiation-aware E(a), theta_m-based initial growth rate)
kmaxc = kt[end]
law = ode_law_all(lt; kband=(kt[1] * 1.0001, kmaxc), arange=(exp(lt.lna[1]), min(1 / (1 + parse(Float64, get(ENV, "P14_ZLAW", "8"))), exp(lt.lna[end]))), nodes=600, scale=Din)
LT = ZL.LawTime(law, bg; order2=true, kref=π / (L / 2.0^LEV))
Dend_k(k) = sum(ZL.lin_c(law, a_end) .* ZL.lin_B(law, k)); Dtau = Dend_k(π / (L / 2.0^LEV))
lg("particle level LEV = ", LEV, " (dx_f = ", L / 2.0^LEV, " h^-1Mpc)")
lg(@sprintf("law (all-matter ODE, rank 2): D_eff(kref=%.0f): a0 %.5e -> z=%g %.5e (x%.2f); err vs CLASS delta_m %.2e (physics: baryon pressure, two-fluid)", LT.kref, ZL.lt_D(LT, a0), z_end, ZL.lt_D(LT, a_end), ZL.lt_D(LT, a_end) / ZL.lt_D(LT, a0), law.err))
# ---- layout (design R_T = RTF x analytic r_tau estimate given in the placeholder file, or the P13_RT_RL override)
R_f = haskey(ENV, "P13_RF_KPC") ? parse(Float64, ENV["P13_RF_KPC"]) * 1e-3 : RF_RL * RL
RT_RL = parse(Float64, get(ENV, "P13_RT_RL", string(RTF * get(tgt, "rtau_RL_est", 100.0))))
R_T0 = RT_RL * RL
lay0 = ZL.many_level_layout(; R_f, R_T=R_T0, dx_f=L / 2.0^LEV, L, R_L=RL, levelmin, w_factor, n_tiers=isempty(NT) ? nothing : parse(Int, NT))
lmax = lay0.lmax; dxf = lay0.dx_f; J = lay0.J; h_top = lay0.h_top
R_S0 = R_T0 * (1 + w_factor); t_ = 4h_top; Rcov0 = R_S0 + t_ / 2 + h_top
E_f = (R_f + 3.5 * dxf * 2) / USED + dxf
pad = 16
okpad(G, lay, Rcov) = all(t -> (t.j == J - 1 ? Rcov : t.r_out) + 3.5 * t.d <= USED * G[lmax-t.j-levelmin+1] * (1 + 1e-9), lay.tiers)
G = ZL.music_patch_extents(; E_f, lmax, levelmin, padding=pad, L)
while !okpad(G, lay0, Rcov0)
    global pad += 1; global G = ZL.music_patch_extents(; E_f, lmax, levelmin, padding=pad, L)
    2 * G[2] > L / 2 && error("padding $pad breaks MUSIC's half-box rule")
end
lg(@sprintf("layout: %d tiers, lmax %d dx_f %.4e (%.2f cells/R_L), R_f %.2f R_L, design R_T %.1f R_L, h_top %.4e = %.1f R_L (NB %d, L_dom %.4e), E_f %.3f R_L, MUSIC padding %d, 2*G[2] = %.1f (<= L/2 = %.0f)",
            J, lmax, dxf, RL / dxf, R_f / RL, RT_RL, h_top, h_top / RL, lay0.NB, lay0.L_dom, E_f / RL, pad, 2G[2], L / 2))
ref_ext = 2E_f / L; ref_c = Tuple(qc0 ./ L)
cfg_fp() = @sprintf("pad=%d lmax=%d ext=%.17g ctr=%s lmin=%d tf=%s", pad, lmax, ref_ext, string(ref_c), levelmin, string(s8_in))
function music_job(name, tf, s8)
    d = joinpath(wd, "music_" * name); fp = joinpath(d, "layout.txt"); stale = !(isfile(fp) && read(fp, String) == cfg_fp()); t0 = time()
    out = run_music13(music_conf13(d; levelmin, levelmax=lmax, ref_center=ref_c, ref_extent=(ref_ext, ref_ext, ref_ext), padding=pad, tf, sigma8=s8); force=stale)
    write(fp, cfg_fp()); lg(@sprintf("MUSIC %-8s %.1f s%s", name, time() - t0, stale ? "" : " (cached)"))
    m = ZL.read_music_generic(out; boxlength=L, shift=ZL.music_domain_shift(joinpath(d, "music.conf_log.txt")), fields=(:delta,))
    D_ = ZL.music_dplus_start(joinpath(d, "music.conf_log.txt")); abs(D_ / Din - 1) < 2e-4 || error("D+ mismatch $D_ vs $Din")
    return m
end
tic("music_inside"); in1 = music_job("inside", tf_in, s8_in); toc("music_inside")
if stage == "music"; tic("music_outside"); music_job("outside", tf_out, s8_out); toc("music_outside"); lg("stage music done"); exit(0); end
q_ref = collect(ZL.music_level_center(in1, in1.levelmax; near=qc0)); origin = ZL.lattice_origin(in1, in1.levelmax)
lg(@sprintf("finest patch centre offset from the target: %s h^-1Mpc = %s finest cells; levels %d..%d", string(round.(q_ref .- qc0, sigdigits=3)), string(round.((q_ref .- qc0) ./ dxf, digits=2)), in1.levelmin, in1.levelmax))
Gact = fill(Inf, length(in1.levels))
for (il, lev) in enumerate(in1.levels)
    lev.level == in1.levelmin && continue
    st = ZL.music_true_start(in1, lev.level); dxl = L / 2.0^lev.level
    cl = [Float64(origin.idx2[a]) / 2.0^(origin.level - lev.level + 1) for a in 1:3]
    Gact[il] = minimum(min(cl[a] - st[a], st[a] + lev.n[a] - cl[a]) for a in 1:3) * dxl
end
rin0, rout0 = tier_rin(lay0, Rcov0; lmax, levelmin, G, L, used_frac=USED)
dummy = ld -> (zeros(ld.n..., 3), nothing, zeros(3), zeros(3))
tic("rtau"); src0 = tiered_sources(in1, nothing; q_ref, D=Din, provider=dummy, origin, rin=rin0, smax=40 * R_T0); toc("rtau")
radii = exp.(range(log(2 * dxf), log(30 * R_T0), length=300))
dbar = ZL.tophat_profile(src0.qrel, src0.delta, src0.V, radii)
Dr = [Dend_k(2.5 / r) for r in radii]                       # D_eff(k = 2.5/r, z_end) in the same normalisation as Dtau
y = Dr .* dbar; yN = Dtau .* dbar                           # scale-matched (used) and fine-Nyquist (the P12/P13b convention; logged only)
function last_crossing(r, y, tau; rmax)                      # outermost downward crossing y: >= tau -> < tau with r <= rmax; NaN if none
    out = NaN
    for i in 1:length(r)-1
        r[i+1] <= rmax && y[i] >= tau && y[i+1] < tau && (out = exp(log(r[i]) + (y[i] - tau) / (y[i] - y[i+1]) * (log(r[i+1]) - log(r[i]))))
    end
    out
end
rt_first = ZL.crossing_radius(radii, y, tau; rstart=radii[1]); rt = last_crossing(radii, y, tau; rmax=8 * R_T0)
rtN_first = ZL.crossing_radius(radii, yN, tau; rstart=radii[1]); rtN = last_crossing(radii, yN, tau; rmax=8 * R_T0)
lg(@sprintf("r_tau variants [R_L]: scale-matched D: first crossing %.1f, LAST crossing %.1f (USED) ; fine-Nyquist D: first %.1f, last %.1f ; max y beyond the last crossing out to 8 R_T0: %.3f",
            rt_first / RL, rt / RL, rtN_first / RL, rtN / RL, maximum(y[(radii .> rt) .& (radii .<= 8 * R_T0)])))
lg(@sprintf("r_tau(%.2f, z_end=%g) on the embedded field (last crossing, scale-matched D) = %.4e h^-1Mpc = %.1f R_L (design R_T = %.1f R_L); D_eff(Nyquist)(z_end)/D_eff(z_start) = %.3f", tau, z_end, rt, rt / RL, RT_RL, Dtau / Din))
open(joinpath(wd, "rtau_profile.csv"), "w") do io; println(io, "r_RL,y_scalematched,y_nyquistD,dbar"); for i in eachindex(radii); @printf(io, "%.8e,%.8e,%.8e,%.8e\n", radii[i] / RL, y[i], yN[i], dbar[i]); end; end
stage == "rtau" && (lg("stage rtau done"); exit(0))
isnan(rt) && error("r_tau not found")
rt <= R_T0 * 1.0001 || error(@sprintf("r_tau %.1f R_L exceeds the layout design R_T %.1f R_L: rerun with P13_RT_RL >= %.0f", rt / RL, RT_RL, rt / RL))
R_T = floor(rt / (0.1RL)) * 0.1RL
lay = ZL.many_level_layout(; R_f, R_T, dx_f=L / 2.0^LEV, L, R_L=RL, levelmin, w_factor, n_tiers=J)
lay.J == J && lay.lmax == lmax || error("tier count changed with R_T")
R_S = lay.R_S; h_top = lay.h_top; t_ = 4h_top; Rcov = R_S + t_ / 2 + h_top
okpad(G, lay, Rcov) || error("the final layout violates the used-fraction rule for the MUSIC patches")
rin, rout = tier_rin(lay, Rcov; lmax, levelmin, G, L, used_frac=USED)
lg(@sprintf("FINAL R_T = r_tau = %.2f R_L (%.4e h^-1Mpc); R_S = %.4e (%.1f R_L), taper t = %.3e, Rcov = %.1f R_L, NB %d, L_dom %.4e (%.0f R_L); tier boundaries [R_L]: %s",
            R_T / RL, R_T, R_S, R_S / RL, t_, Rcov / RL, lay.NB, lay.L_dom, lay.L_dom / RL, join([@sprintf("%.1f", t.r_out / RL) for t in lay.tiers], " ")))
lg("level  rin[R_L]  rout[R_L]  : " * join([@sprintf("%d:%.1f/%.1f", l, rin[l] / RL, get(rout, l, NaN) / RL) for l in sort(collect(keys(rin)); rev=true)], "  "))
for (nm, ch) in (("rules: tier_shell_check", () -> ZL.tier_shell_check(; r_out=[t.r_out for t in lay.tiers], dx_f=dxf, B=8)),
                 ("rules: coarse_tile_check", () -> ZL.coarse_tile_check(; R_f, h_top, B=8, R_S, t=t_, nbuf=1)),
                 ("rules: ext_validity_check", () -> ZL.ext_validity_check(; h_top, R_S, t=t_, n_amr=J - 1)))
    r = ch(); lg(nm, " OK ", string(r))
end
lg(@sprintf("rule R_f >= 2.6 R_L: R_f = %.2f R_L OK ; marg_fac = 3 ; B = 8", R_f / RL)); R_f >= 2.6 * RL || error("R_f < 2.6 R_L")
# ---- engine, DeepDisp (inside)
eng = StreamFFT.Engine(Float32; budget=Int(20 * 2^30)); DD.use_engine!(eng); DD.FASTFIT[] = true
mkprov(f, o) = DD.deepdisp_provider(; order=o, filter=f)
smax_in = R_T + 4 * h_top
cin = joinpath(wd, "cache", "src_in.jls"); cout = joinpath(wd, "cache", "src_out.jls")
if isfile(cin); lg("loading cached src_in"); src_in = deserialize(cin)
else; tic("deepdisp_in"); src_in = tiered_sources_law(in1, in1; q_ref, D=Din, law, make_provider=mkprov, origin, rin, smax=smax_in, verbose=true); toc("deepdisp_in"); serialize(cin, src_in); end
lg(@sprintf("inside sources: %d cells in s < %.0f R_L", length(src_in), smax_in / RL))
tic("music_outside"); out1 = music_job("outside", tf_out, s8_out); toc("music_outside")
for (a, b) in zip(in1.levels, out1.levels); (a.start == b.start && a.n == b.n) || error("inside/outside layouts differ at level $(a.level)"); end
if isfile(cout); lg("loading cached src_out"); src_out = deserialize(cout)
else; tic("deepdisp_out"); src_out = tiered_sources_law(out1, out1; q_ref, D=Din, law, make_provider=mkprov, origin, rin, verbose=false); toc("deepdisp_out"); serialize(cout, src_out); end
DD.use_engine!(nothing); StreamFFT.report(eng)
lg(@sprintf("outside sources: %d elements, tiling err %.2e (sum V / L^3 - 1); per level own cells: %s", length(src_out), ZL.nested_check_tiling(src_out), string(src_out.level_sizes)))
ZL.nested_check_tiling(src_out) < 1e-12 || error("outside tiling is not exact")
let mx = 0.0, bad = String[]
    for (il, l) in enumerate(src_out.levels)
        o = src_out.level_offsets[il]; n = src_out.level_sizes[il]; n == 0 && continue
        r = vec(sqrt.(sum(abs2, src_out.qrel[:, o+1:o+n]; dims=1))); dxl = src_out.level_dx[il]
        l == levelmin && continue
        used = (maximum(r) + 0.866 * dxl) / Gact[il]; mx = max(mx, used); used > 0.76 && push!(bad, @sprintf("level %d used/inscribed %.3f", l, used))
    end
    lg(@sprintf("max used/inscribed over levels: %.3f %s", mx, isempty(bad) ? "" : "WARN: " * join(bad, "; ")))
end
# ---- frame from the OUTSIDE (filtered) field; table; hybrid particles (as P12)
lg("bulk psi (out - in): ", string(round.(src_out.bulk .- src_in.bulk, sigdigits=3)))
mpsi = ZL.nested_mean_psi(src_out, R_T)
NS = ZL.nested_setup(src_out; R_N=R_T, w=w_factor * R_T, h_top, t=t_, l_max=24, mean_psi=mpsi, law=LT)
lg("nested_setup info: ", string(NS.info))
vr = ZL.nested_valid_range(NS; Dgrid=range(LT.D[1], LT.D[end]; length=120))
a_run_t = 1 / (1 + z_run); D_end = ZL.lt_D(LT, a_run_t); D_end15 = ZL.lt_D(LT, a_end)
D_run = min(D_end * 1.002, 0.98 * vr.Dmax, LT.D[end] * 0.999)
lg(@sprintf("law range: a = %.5f..%.5f (z = %.2f..%.2f), D = %.5f..%.5f ; nested_valid_range Dmax = %.5f (z = %.2f) [grid end %.5f] ; D(z=%g) = %.5f, D(z=%g) = %.5f -> D_run = %.5f (z = %.2f)",
            LT.a[1], LT.a[end], 1 / LT.a[1] - 1, 1 / LT.a[end] - 1, LT.D[1], LT.D[end], vr.Dmax, 1 / ZL.lt_a(LT, min(vr.Dmax, LT.D[end])) - 1, vr.D[end], z_end, D_end15, z_run, D_end, D_run, 1 / ZL.lt_a(LT, D_run) - 1))
D_run >= D_end || lg(@sprintf("WARNING: the run is cut at z = %.2f (D_run %.5f < D(z_run) %.5f)", 1 / ZL.lt_a(LT, D_run) - 1, D_run, D_end))
D_run < 1.1 * LT.D[1] && error("table valid only to D_max < 1.1 D_start")
# (c) the frame question: zone-N mean displacement of the inside (unfiltered) and outside (filtered) fields, per order, in units of R_T at D(a_start) and D(z_end)
let mi = ZL.nested_mean_psi(src_in, R_T), mo = mpsi
    for (lab, D) in (("a_start", LT.D[1]), ("z=15", D_end15))
        w = ZL.lt_weights(LT, D)[1:size(mi, 2)]; xi = [sum(w[o] * mi[c, o] for o in eachindex(w)) for c in 1:3]; xo = [sum(w[o] * mo[c, o] for o in eachindex(w)) for c in 1:3]
        lg(@sprintf("FRAME (i) %s: zone-N mean displacement  inside(unfiltered) %s  outside(filtered, the table frame) %s  difference %.3e = %.3e R_T (|outside| %.3e)", lab,
                    string(round.(xi, sigdigits=4)), string(round.(xo, sigdigits=4)), norm(xi .- xo), norm(xi .- xo) / R_T, norm(xo)))
    end
end
ic = ZL.hybrid_particles(src_in, R_T; a0, Omega_m=COSMO13.Omega_m, law=LT)
tier_of = lmax .- ic.level; nzone = NS.info.n_N
length(ic.V) == nzone || error("particle count $(length(ic.V)) != table zone-N element count $nzone")
sumV_in = sum(ic.V); sumV_N = sum(NS.src.V[NS.idxN]); abs(sumV_in / sumV_N - 1) < 1e-12 || error("particle volume differs from the table's zone N")
lg(@sprintf("S2(a) partition: %d particles = table zone-N elements, sum V ratio - 1 = %.2e", length(ic.V), sumV_in / sumV_N - 1))
lg("particles per tier: ", join([@sprintf("t%d:%d", j, count(==(j), tier_of)) for j in 0:J-1], " "), @sprintf(" ; total %d ; |p_f0| %.3e", length(ic.V), norm(ic.p_f0)))
tic("table")
tab = ZL.generate_table_nested(NS; N_t=NTAB, Drange=(LT.D[1] * DSTART, D_run), device=:gpu, Omega_m=COSMO13.Omega_m, filter_kc=kc, filter_n=nsg, rel_frame=true,
                               cosmology=Dict("box_size" => L, "Omega_m" => COSMO13.Omega_m, "Omega_b" => COSMO13.Omega_b, "H0" => COSMO13.H0, "sigma_8" => s8_in, "n_s" => COSMO13.nspec, "z_start" => ZSTART13),
                               provenance=Dict("panphasia_descriptor" => DESC13, "p16" => "level-$(LEV), R_f = 2.6 R_L, P13c layout, table D domain from D(a_start), law to z=8; selected 3-sigma 1e6 Msun target; all-matter ODE growth law rank 2, CLASS delta_m z=200, spherical tiers, level-$(LEV) particles", "target_nu" => tgt["nu_sigma"]), growth=ZL.law_dict(LT, law))
tab.criterion["q_ref_level"] = origin.level; tab.criterion["q_ref_idx2"] = join(string.(origin.idx2), ",")
toc("table")
tp = joinpath(wd, "table.h5"); ZL.write_table(tp, tab)
lg(@sprintf("table: D in [%.5f, %.5f], shell %d elements (order %d)", tab.domain[1], tab.domain[2], length(tab.shell.V), tab.lpt_order))
ip = joinpath(wd, "ics.h5"); ZL.write_deep_zoom_ics(ip, ic; attrs=Dict("R_N" => R_T, "R_T" => R_T, "levelmax" => lmax, "spec" => "zoom_P16", "descriptor" => DESC13), origin)
h5open(joinpath(wd, "ics_tiers.h5"), "w") do h
    h["tier"] = Int8.(tier_of); h["r_out"] = [t.r_out for t in lay.tiers]; h["r_in"] = [t.r_in for t in lay.tiers]; h["d"] = [t.d for t in lay.tiers]
end
a_run = min(ZL.lt_a(LT, D_run), a_run_t)
cfg = Dict{String,Any}("name" => "zoom_P16", "table" => tp, "ics" => ip, "tiers" => joinpath(wd, "ics_tiers.h5"), "Omega_m" => LT.bg.Ωc + LT.bg.Ωb, "NB" => lay.NB, "L" => lay.L_dom, "h_top" => h_top,
                       "levelmax" => lmax, "dx_fine" => dxf, "J" => J, "a_start" => a0, "a_end" => a_run, "z_end_requested" => z_run, "z_end_valid" => 1 / a_run - 1,
                       "R_f" => R_f, "R_N" => R_T, "R_T" => R_T, "R_S" => R_S, "t" => t_, "R_L" => RL, "target_centre" => qc0, "target_nu" => tgt["nu_sigma"],
                       "n_particles" => length(ic.V), "tier_d" => [t.d for t in lay.tiers], "tier_rout" => [t.r_out for t in lay.tiers], "tier_eps" => [t.eps for t in lay.tiers], "source_mode" => "all")
open(joinpath(wd, "run.toml"), "w") do io; TOML.print(io, cfg); end
lg(@sprintf("PREP DONE in %.1f s wall (%.2f h)", time() - T0, (time() - T0) / 3600))
