# P12 (pilot 2): prepare the 1-particle-per-R_L microhalo zoom (P8 target, 9 spacing-doubling tiers R_f = 115 R_L ... R_T = r_tau(0.4, z_end = 28), z_start = 1000).  Based on prepare_p12.jl.  Follows p8/prepare_microhalo.jl with
#   * the P9 many-level layout (spherical tiers, `tiered_sources`),   * GPU DeepDisp (StreamFFT) for all levels,   * levelmin 8.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB julia -t 16 --project=lib/ZoomLPT/scripts/p10 prepare_p12.jl <workdir>
# env: P12_RT_RL (layout design R_T in R_L, default 1.3e4), P12_RF_RL (115), P12_PER_RL (1), P12_LEVELMIN (9), P12_NTIERS (9), P12_ZEND (28), P12_STAGE (music|rtau|all)
using ZoomLPT, CUDA, StreamFFT, FFTW, HDF5, TOML, Printf, Statistics, LinearAlgebra, DelimitedFiles, Serialization
const ZL = ZoomLPT; const DD = ZL.DeepDisp
include(joinpath(@__DIR__, "..", "p8", "common8.jl")); include(joinpath(@__DIR__, "..", "p8", "load.jl")); include(joinpath(@__DIR__, "tiered.jl"))
FFTW.set_num_threads(1); LinearAlgebra.BLAS.set_num_threads(16)
wd = ARGS[1]; mkpath(wd); mkpath(joinpath(wd, "cache"))
levelmin = parse(Int, get(ENV, "P12_LEVELMIN", "9")); RT_RL = parse(Float64, get(ENV, "P12_RT_RL", "1.3e4")); RF_RL = parse(Float64, get(ENV, "P12_RF_RL", "115.0")); PER_RL = parse(Float64, get(ENV, "P12_PER_RL", "1"))
stage = get(ENV, "P12_STAGE", "all"); z_end = parse(Float64, get(ENV, "P12_ZEND", "28")); z_run = z_end; NT = parse(Int, get(ENV, "P12_NTIERS", "9")); tau = 0.4; w_factor = 0.64; USED = 0.7
logf = open(joinpath(wd, "driver.log"), "a"); lg(args...) = (s = string(args...); println(s); println(logf, s); flush(logf))
T0 = time(); tm = Dict{String,Float64}()
tic(name) = (tm[name] = time())
toc(name) = (dt = time() - tm[name]; lg(@sprintf("[time] %s: %.1f s", name, dt)); dt)
tf_in = joinpath(P8ROOT, "tf", "tf_cdm_z1000_m100_T30.txt"); sigA = parse(Float64, strip(read(joinpath(P8ROOT, "tf", "sigmaA_z1000.txt"), String)))
Din = ZL.lcdm_growth_ratio(1000.0; Om=C8.Omega_m); s8_in = sigA / Din
tg = h5open(joinpath(P8ROOT, "target", "target.h5")) do h; (; center=read(h["center"]), nu=read(h["nsigma"])[end], env=read(h["env_nsigma_1Mpc"]), RL=read(HDF5.attributes(h)["R_L"])); end
qc0 = tg.center; RL = tg.RL; L = BOX8; a0 = 1 / 1001; a_end = 1 / (1 + z_end)
lg("== prepare_p12 ", wd, "  target ", qc0, " nu(R_L) ", tg.nu, " env ", tg.env, " R_L ", RL)
# ---- outside (filtered) transfer: inside table x supergaussian
A = readdlm(tf_in; comments=true, comment_char='#'); kt = A[:, 1]; Tt = A[:, 7] .* kt .^ 2
kNyq = π * 2^levelmin / L; kc = 0.5 * kNyq; nsg = 6.0
Tout = max.(Tt .* exp.(-(kt ./ kc) .^ nsg), 1e-30 .* Tt)
sig_of(T) = sqrt(sum(0.5 * (Δ_R(kt[i]) * T[i]^2 * W_th(8kt[i])^2 + Δ_R(kt[i+1]) * T[i+1]^2 * W_th(8kt[i+1])^2) * log(kt[i+1] / kt[i]) for i in 1:length(kt)-1))
tf_out = joinpath(wd, "tf_outside.txt"); s8_out = sig_of(Tout) / Din
open(tf_out, "w") do io
    println(io, "# P12 outside camb_file: inside table x exp(-(k/kc)^6), kc = $kc h/Mpc")
    for i in eachindex(kt); @printf(io, "%.12e %.12e %.12e 1 1 1 %.12e 1 1 1 1 1 1\n", kt[i], Tout[i] / kt[i]^2, Tout[i] / kt[i]^2, Tout[i] / kt[i]^2); end
end
lg(@sprintf("transfer: inside sigma_8conf %.6f ; outside k_c %.4f h/Mpc sigma_8conf %.6f", s8_in, kc, s8_out))
# ---- growth law
bg, lt = load_lin(; zstart=1000.0, kmax_ext=1e8)
law = ode_law(lt, :c; kband=(exp(lt.lnk[:c][1]) * 1.0001, 1e8), arange=(exp(lt.lna[1]), 1 / 26.0), nodes=600, scale=Din)
LT = LawTime(law, bg; order2=true, kref=1e6)
Dend_k(k) = sum(lin_c(law, a_end) .* lin_B(law, k)); Dtau = Dend_k(1e6)
lg(@sprintf("law: ODE rank 2, D_eff(1e6): a0 %.5e -> z=30 %.5e (x%.2f); err vs CLASS %.2e", ZL.lt_D(LT, a0), ZL.lt_D(LT, a_end), ZL.lt_D(LT, a_end) / ZL.lt_D(LT, a0), law.err))
# ---- layout (design R_T)
R_f = RF_RL * RL; R_T0 = RT_RL * RL
lay0 = ZL.many_level_layout(; R_f, R_T=R_T0, dx_f=RL / PER_RL, L, R_L=RL, levelmin, w_factor, n_tiers=NT)
lmax = lay0.lmax; dxf = lay0.dx_f; J = lay0.J; h_top = lay0.h_top
R_S0 = R_T0 * (1 + w_factor); t_ = 4h_top; Rcov0 = R_S0 + t_ / 2 + h_top
E_f = (R_f + 3.5 * dxf * 2) / USED + dxf
pad = 16
function okpad(G, lay, Rcov)
    all(t -> (t.j == J - 1 ? Rcov : t.r_out) + 3.5 * t.d <= USED * G[lmax-t.j-levelmin+1] * (1 + 1e-9), lay.tiers)
end
G = ZL.music_patch_extents(; E_f, lmax, levelmin, padding=pad, L)
while !okpad(G, lay0, Rcov0)
    global pad += 1; global G = ZL.music_patch_extents(; E_f, lmax, levelmin, padding=pad, L)
    2 * G[2] > L / 2 && error("padding $pad breaks MUSIC's half-box rule")
end
lg(@sprintf("layout: %d tiers, lmax %d dx_f %.4e (%.2f cells/R_L), R_f %.2f R_L, design R_T %.0f R_L, h_top %.4e = %.1f R_L (NB %d, L_dom %.4e), E_f %.3f R_L, MUSIC padding %d (G22/d22 = %.1f), 2*G[2] = %.1f (<= L/2 = %.0f)",
            J, lmax, dxf, RL / dxf, R_f / RL, R_T0 / RL, h_top, h_top / RL, lay0.NB, lay0.L_dom, E_f / RL, pad, G[lmax-(J-1)-levelmin+1] / (L / 2.0^(lmax - J + 1)), 2G[2], L / 2))
ref_ext = 2E_f / L
cfg_fp() = @sprintf("pad=%d lmax=%d ext=%.17g ctr=%s lmin=%d", pad, lmax, ref_ext, string(Tuple(qc0 ./ L)), levelmin)
function music_job(name, tf, s8)
    d = joinpath(wd, "music_" * name); fp = joinpath(d, "layout.txt"); stale = !(isfile(fp) && read(fp, String) == cfg_fp()); t0 = time()
    out = run_music8(music_conf8(d; levelmin, levelmax=lmax, tf, sigma8=s8, ref_center=Tuple(qc0 ./ L), ref_extent=(ref_ext, ref_ext, ref_ext), padding=pad); force=stale)
    write(fp, cfg_fp()); lg(@sprintf("MUSIC %-8s %.1f s%s", name, time() - t0, stale ? "" : " (cached)"))
    m = ZL.read_music_generic(out; boxlength=L, shift=ZL.music_domain_shift(joinpath(d, "music.conf_log.txt")), fields=(:delta,))
    D_ = ZL.music_dplus_start(joinpath(d, "music.conf_log.txt")); abs(D_ / Din - 1) < 2e-4 || error("D+ mismatch $D_ vs $Din")
    return m
end
tic("music_inside"); in1 = music_job("inside", tf_in, s8_in); toc("music_inside")
q_ref = collect(ZL.music_level_center(in1, in1.levelmax; near=qc0)); origin = ZL.lattice_origin(in1, in1.levelmax)
lg(@sprintf("finest patch centre offset from the target: %s h^-1Mpc = %.2f finest cells; levels %d..%d", string(round.(q_ref .- qc0, sigdigits=3)), maximum(abs, q_ref .- qc0) / dxf, in1.levelmin, in1.levelmax))
# actual inscribed half-extents (guaranteed G is a lower bound)
Gact = fill(Inf, length(in1.levels))
for (il, lev) in enumerate(in1.levels)
    lev.level == in1.levelmin && continue
    st = ZL.music_true_start(in1, lev.level); dxl = L / 2.0^lev.level
    cl = [Float64(origin.idx2[a]) / 2.0^(origin.level - lev.level + 1) for a in 1:3]
    Gact[il] = minimum(min(cl[a] - st[a], st[a] + lev.n[a] - cl[a]) for a in 1:3) * dxl
end
# ---- r_tau on the embedded (inside) field with the tier selection (dummy displacements)
rin0, rout0 = tier_rin(lay0, Rcov0; lmax, levelmin, G, L, used_frac=USED)
dummy = ld -> (zeros(ld.n..., 3), nothing, zeros(3), zeros(3))
tic("rtau"); src0 = tiered_sources(in1, nothing; q_ref, D=Din, provider=dummy, origin, rin=rin0, smax=3e4 * RL); toc("rtau")
radii = exp.(range(log(2 * dxf), log(2.5e4 * RL), length=300))
y = Dtau .* ZL.tophat_profile(src0.qrel, src0.delta, src0.V, radii)
rt = ZL.crossing_radius(radii, y, tau; rstart=radii[1])
lg(@sprintf("r_tau(%.2f, z_end=%g) on the embedded field = %.4e h^-1Mpc = %.1f R_L (design R_T = %.0f R_L); D_eff(z=30,1e6)/Din = %.3f", tau, z_end, rt, rt / RL, RT_RL, Dtau / Din))
open(joinpath(wd, "rtau_profile.csv"), "w") do io; println(io, "r_RL,y"); for i in eachindex(radii); @printf(io, "%.8e,%.8e\n", radii[i] / RL, y[i]); end; end
stage == "rtau" && (lg("stage rtau done"); exit(0))
isnan(rt) && error("r_tau not found")
rt <= R_T0 * 1.0001 || error(@sprintf("r_tau %.1f R_L exceeds the layout design R_T %.1f R_L (MUSIC padding insufficient): rerun with P12_RT_RL >= %.0f", rt / RL, RT_RL, rt / RL))
# final R_T = r_tau (rounded down to 0.1 R_L); tier radii re-solved on it (the MUSIC patches were sized for the larger design R_T0 so every rule still holds)
R_T = floor(rt / (0.1RL)) * 0.1RL
lay = ZL.many_level_layout(; R_f, R_T, dx_f=RL / PER_RL, L, R_L=RL, levelmin, w_factor, n_tiers=NT)
lay.J == J && lay.lmax == lmax || error("tier count changed with R_T")
R_S = lay.R_S; h_top = lay.h_top; t_ = 4h_top; Rcov = R_S + t_ / 2 + h_top
okpad(G, lay, Rcov) || error("the final layout violates the used-fraction rule for the MUSIC patches")
rin, rout = tier_rin(lay, Rcov; lmax, levelmin, G, L, used_frac=USED)
lg(@sprintf("FINAL R_T = r_tau = %.2f R_L (%.4e h^-1Mpc); R_S = %.4e (%.1f R_L), taper t = %.3e, Rcov = %.1f R_L, NB %d, L_dom %.4e (%.0f R_L); tier boundaries [R_L]: %s",
            R_T / RL, R_T, R_S, R_S / RL, t_, Rcov / RL, lay.NB, lay.L_dom, lay.L_dom / RL, join([@sprintf("%.1f", t.r_out / RL) for t in lay.tiers], " ")))
lg("level  rin[R_L]  rout[R_L]  : " * join([@sprintf("%d:%.1f/%.1f", l, rin[l] / RL, get(rout, l, NaN) / RL) for l in sort(collect(keys(rin)); rev=true)], "  "))
for (nm, ch) in (("rules: tier_shell_check", () -> ZL.tier_shell_check(; r_out=[t.r_out for t in lay.tiers], dx_f=dxf, B=8)),
                 ("rules: coarse_tile_check", () -> ZL.coarse_tile_check(; R_f, h_top, B=8, R_S, t=t_, nbuf=1)))
    r = ch(); lg(nm, " OK ", string(r))
end
# ---- engine
eng = StreamFFT.Engine(Float32; budget=Int(40 * 2^30)); DD.use_engine!(eng); DD.FASTFIT[] = true
mkprov(f, o) = DD.deepdisp_provider(; order=o, filter=f)
smax_in = R_T + 4 * h_top
cin = joinpath(wd, "cache", "src_in.jls"); cout = joinpath(wd, "cache", "src_out.jls")
if isfile(cin)
    lg("loading cached src_in"); src_in = deserialize(cin)
else
    tic("deepdisp_in"); src_in = tiered_sources_law(in1, in1; q_ref, D=Din, law, make_provider=mkprov, origin, rin, smax=smax_in, verbose=true); toc("deepdisp_in"); serialize(cin, src_in)
end
lg(@sprintf("inside sources: %d cells in s < %.0f R_L", length(src_in), smax_in / RL))
tic("music_outside"); out1 = music_job("outside", tf_out, s8_out); toc("music_outside")
for (a, b) in zip(in1.levels, out1.levels); (a.start == b.start && a.n == b.n) || error("inside/outside layouts differ at level $(a.level)"); end
if isfile(cout)
    lg("loading cached src_out"); src_out = deserialize(cout)
else
    tic("deepdisp_out"); src_out = tiered_sources_law(out1, out1; q_ref, D=Din, law, make_provider=mkprov, origin, rin, verbose=false); toc("deepdisp_out"); serialize(cout, src_out)
end
DD.use_engine!(nothing); StreamFFT.report(eng)
lg(@sprintf("outside sources: %d elements, tiling err %.2e (sum V / L^3 - 1); per level own cells: %s", length(src_out), ZL.nested_check_tiling(src_out), string(src_out.level_sizes)))
ZL.nested_check_tiling(src_out) < 1e-12 || error("outside tiling is not exact")
# used fraction actually reached (max centre distance + half diagonal of selected cells vs inscribed half-extent of its level)
let mx = 0.0, bad = String[]
    for (il, l) in enumerate(src_out.levels)
        o = src_out.level_offsets[il]; n = src_out.level_sizes[il]; n == 0 && continue
        r = vec(sqrt.(sum(abs2, src_out.qrel[:, o+1:o+n]; dims=1))); dxl = src_out.level_dx[il]
        l == levelmin && continue
        used = (maximum(r) + 0.866 * dxl) / Gact[il]; mx = max(mx, used)
        used > 0.76 && push!(bad, @sprintf("level %d used/inscribed %.3f", l, used))
    end
    lg(@sprintf("max used/inscribed over levels: %.3f %s", mx, isempty(bad) ? "" : "WARN: " * join(bad, "; ")))
end
# ---- frame, validity, table
# FRAME from the OUTSIDE (filtered) field: the table's x_c(a), its l = 1 field and the zone-S shell are then one consistent LPT of one field.  The inside run contains the k > k_c modes too, so its
# bulk flow differs from the filtered one by ~20 % (1.6 of 7.9 h^-1Mpc at the target); the particles are set up RELATIVE to the table frame (zero mean momentum), i.e. the uniform flow/acceleration
# of the k > k_c modes is dropped (Galilean; only their tide is retained in the particles).  A frame from the inside mean fails <g'>/|g_f| = 0.59 (measured).
lg("bulk psi (out - in): ", string(round.(src_out.bulk .- src_in.bulk, sigdigits=3)))
mpsi = ZL.nested_mean_psi(src_out, R_T)
NS = ZL.nested_setup(src_out; R_N=R_T, w=w_factor * R_T, h_top, t=t_, l_max=24, mean_psi=mpsi, law=LT)
lg("nested_setup info: ", string(NS.info))
vr = ZL.nested_valid_range(NS; Dgrid=range(LT.D[1], LT.D[end]; length=120))
D_end = ZL.lt_D(LT, 1 / (1 + z_run)); D_run = min(D_end * 1.002, 0.98 * vr.Dmax); D_run >= D_end || lg(@sprintf("WARNING: table validity D_max = %.5f < D(z_run = %g) = %.5f: the run is cut at z = %.2f", vr.Dmax, z_run, D_end, 1 / ZL.lt_a(LT, D_run) - 1))
lg(@sprintf("zone S: R_S = %.4e, table valid to D_max = %.5f ; D(z_end) = %.5f -> D_run = %.5f (z = %.2f)", R_S, vr.Dmax, D_end, D_run, 1 / ZL.lt_a(LT, D_run) - 1))
D_run < 1.1 * LT.D[1] && error("table valid only to D_max < 1.1 D_start")
ic = ZL.hybrid_particles(src_in, R_T; a0, Omega_m=C8.Omega_m, law=LT)
tier_of = lmax .- ic.level
nzone = NS.info.n_N
length(ic.V) == nzone || error("particle count $(length(ic.V)) != table zone-N element count $nzone")
sumV_in = sum(ic.V); sumV_N = sum(NS.src.V[NS.idxN])
abs(sumV_in / sumV_N - 1) < 1e-12 || error("particle volume differs from the table's zone N")
lg(@sprintf("S2(a) partition: %d particles = table zone-N elements, sum V ratio - 1 = %.2e", length(ic.V), sumV_in / sumV_N - 1))
lg("particles per tier: ", join([@sprintf("t%d:%d", j, count(==(j), tier_of)) for j in 0:J-1], " "), @sprintf(" ; total %d ; |p_f0| %.3e", length(ic.V), norm(ic.p_f0)))
tic("table")
tab = ZL.generate_table_nested(NS; N_t=24, Drange=(LT.D[1] * 0.97, D_run), device=:gpu, Omega_m=C8.Omega_m, filter_kc=kc, filter_n=nsg, rel_frame=true,
                               cosmology=Dict("box_size" => L, "Omega_m" => C8.Omega_m, "Omega_b" => C8.Omega_b, "H0" => C8.H0, "sigma_8" => s8_in, "n_s" => C8.n_s, "z_start" => 1000.0),
                               provenance=Dict("panphasia_descriptor" => DESC_MICROHALO, "p12" => "pilot 2: ODE growth law rank 2, CLASS z=1000 CDM x WIMP cutoff, 9 spherical tiers, 1 particle per R_L", "target_nu" => tg.nu), growth=ZL.law_dict(LT, law))
tab.criterion["q_ref_level"] = origin.level; tab.criterion["q_ref_idx2"] = join(string.(origin.idx2), ",")
toc("table")
tp = joinpath(wd, get(ENV, "P12_TABLE", "table.h5")); ZL.write_table(tp, tab)
lg(@sprintf("table: D in [%.5f, %.5f], shell %d elements (order %d)", tab.domain[1], tab.domain[2], length(tab.shell.V), tab.lpt_order))
ip = joinpath(wd, "ics.h5"); ZL.write_deep_zoom_ics(ip, ic; attrs=Dict("R_N" => R_T, "R_T" => R_T, "levelmax" => lmax, "spec" => "microhalo_P12", "descriptor" => DESC_MICROHALO), origin)
h5open(joinpath(wd, "ics_tiers.h5"), "w") do h
    h["tier"] = Int8.(tier_of); h["r_out"] = [t.r_out for t in lay.tiers]; h["r_in"] = [t.r_in for t in lay.tiers]; h["d"] = [t.d for t in lay.tiers]
end
a_run = min(ZL.lt_a(LT, D_run), 1 / (1 + z_run)) * (D_run >= D_end ? 1.0 : 1.0)
cfg = Dict{String,Any}("name" => "microhalo_P12", "table" => tp, "ics" => ip, "tiers" => joinpath(wd, "ics_tiers.h5"), "Omega_m" => C8.Omega_m, "NB" => lay.NB, "L" => lay.L_dom, "h_top" => h_top,
                       "levelmax" => lmax, "dx_fine" => dxf, "J" => J, "a_start" => a0, "a_end" => a_run, "z_end_requested" => z_end, "z_end_valid" => 1 / a_run - 1,
                       "R_f" => R_f, "R_N" => R_T, "R_T" => R_T, "R_S" => R_S, "t" => t_, "R_L" => RL, "target_centre" => qc0, "target_nu" => tg.nu,
                       "n_particles" => length(ic.V), "tier_d" => [t.d for t in lay.tiers], "tier_rout" => [t.r_out for t in lay.tiers], "tier_eps" => [t.eps for t in lay.tiers])
open(joinpath(wd, get(ENV, "P12_RUNTOML", "run.toml")), "w") do io; TOML.print(io, cfg); end
lg(@sprintf("PREP DONE in %.1f s wall (%.2f h)", time() - T0, (time() - T0) / 3600))
