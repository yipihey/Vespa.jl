# P13b task 2: the SEARCH hierarchy.  A MUSIC2-deep nested run (levelmin 9 ... search level, finest patch NFIN^3) around a recorded random location; GPU DeepDisp (frame-relative,
# StreamFFT) -> delta(D=1) and the tidal tensor T_ij(D=1) on the search patch, written to search_patch.h5 (format `vespa-p13b-search/1`, see the report).
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 16 --project=lib/ZoomLPT/scripts/p10 search13.jl <workdir>
# env: P13_SLEVEL (23), P13_NFIN (1024), P13_LEVELMIN (9), P13_STAGE (music|all), P13_PADDING (16), P13_TF (internal|camb), P13_PADFRAC (0.5)
using ZoomLPT, CUDA, StreamFFT, FFTW, HDF5, Printf, Statistics, LinearAlgebra, Random, Dates, TOML, DelimitedFiles
const ZL = ZoomLPT; const DD = ZL.DeepDisp
include(joinpath(@__DIR__, "common13.jl")); include(joinpath(@__DIR__, "lin13.jl"))
FFTW.set_num_threads(1); LinearAlgebra.BLAS.set_num_threads(16)
wd = ARGS[1]; mkpath(wd)
slevel = parse(Int, get(ENV, "P13_SLEVEL", "23")); nfin = parse(Int, get(ENV, "P13_NFIN", "1024")); levelmin = parse(Int, get(ENV, "P13_LEVELMIN", "9"))
stage = get(ENV, "P13_STAGE", "all"); pad = parse(Int, get(ENV, "P13_PADDING", "16")); padfrac = parse(Float64, get(ENV, "P13_PADFRAC", "0.5")); tfmode = "camb"
logf = open(joinpath(wd, "driver.log"), "a"); lg(args...) = (s = string(args...); println(s); println(logf, s); flush(logf))
T0 = time(); tm = Dict{String,Float64}(); tic(n) = (tm[n] = time()); toc(n) = (dt = time() - tm[n]; lg(@sprintf("[time] %s: %.1f s", n, dt)); dt)
L = BOX13; dxs = L / 2.0^slevel
# ---- location rule: ONE uniform draw of the lattice cell at the search level, seeded (MersenneTwister(DESC_SEED13 + 1)); nothing else enters
rng = MersenneTwister(DESC_SEED13 + 1); u = rand(rng, 3)
cidx = Int64.(floor.(u .* 2.0^slevel))                        # lattice index of the centre cell at the search level (true frame)
qs = (cidx .+ 0.5) .* dxs
lg(@sprintf("search location (uniform draw, seed %d): u = %s -> level-%d cell %s, q = %s h^-1Mpc  (box fraction %s)", DESC_SEED13 + 1, string(round.(u, digits=6)), slevel, string(cidx), string(round.(qs, digits=5)), string(cidx ./ 2.0^slevel .+ 0.5 / 2.0^slevel)))
open(joinpath(wd, "location.toml"), "w") do io; TOML.print(io, Dict("rule" => "uniform draw u in [0,1)^3 with MersenneTwister(DESC_SEED13+1); centre cell = floor(u*2^level) at the search level", "seed" => DESC_SEED13 + 1, "u" => u, "level" => slevel, "cell_idx" => cidx, "q_hMpc" => qs, "descriptor" => DESC13)); end
# ---- MUSIC
ref_c = Tuple(cidx ./ 2.0^slevel .+ 0.5 / 2.0^slevel); ref_ext = nfin / 2.0^slevel
mdir = joinpath(wd, "music_search")
bg0, lt0 = load_lin13(); tfs = write_tfs13(wd, lt0; levelmin)
conf = music_conf13(mdir; levelmin, levelmax=slevel, ref_center=ref_c, ref_extent=(ref_ext, ref_ext, ref_ext), padding=pad, tf=tfs.tf_in, sigma8=tfs.s8_in)
lg("MUSIC conf ref_center=", ref_c, " ref_extent(full, box fraction)=", ref_ext, " padding ", pad)
tic("music"); stale = !isfile(joinpath(mdir, "ic.hdf5")); out = run_music13(conf); stale && toc("music")
m = ZL.read_music_generic(out; boxlength=L, shift=ZL.music_domain_shift(joinpath(mdir, "music.conf_log.txt")), fields=(:delta,))
Dm = ZL.music_dplus_start(joinpath(mdir, "music.conf_log.txt"))
lg(@sprintf("MUSIC levels %d..%d, shift %s, D+_MUSIC(z=200) = %.8f; patch sizes: %s", m.levelmin, m.levelmax, string(m.shift), Dm, join([string(l.level, ":", l.n[1], "x", l.n[2], "x", l.n[3]) for l in m.levels], " ")))
stage == "music" && (lg("stage music done"); exit(0))
q_ref = collect(ZL.music_level_center(m, m.levelmax; near=qs)); origin = ZL.lattice_origin(m, m.levelmax)
fin = m.levels[end]; st_true = Int64.(ZL.music_true_start(m, m.levelmax))
lg(@sprintf("finest patch %s cells at true lattice start %s; centre %s (offset from the drawn cell: %s cells)", string(fin.n), string(st_true), string(round.(q_ref, digits=5)), string(round.((q_ref .- qs) ./ dxs, digits=2))))
# ---- DeepDisp over the levels, keep the finest level's T (and delta)
eng = StreamFFT.Engine(Float32; budget=Int(20 * 2^30)); DD.use_engine!(eng); DD.FASTFIT[] = true
function solve_levels(m1, D, q_ref)
    pr = nothing; plv = nothing; lmin = m1.levelmin; nlev = length(m1.levels)
    for (il, lev) in enumerate(m1.levels)
        l = lev.level; nl = Int64(2)^l; f = Int64(2)^(l - lmin)
        st = il == 1 ? (0, 0, 0) : ntuple(d -> Int64(mod(Int64(ZL.music_true_start(m1, l)[d]) + Int64(m1.shift[d]) * f, nl)), 3)
        dx = L / 2.0^l
        gt = ntuple(d -> mod(Int64(floor(q_ref[d] / dx)), nl), 3); gs = ntuple(d -> mod(gt[d] + Int64(m1.shift[d]) * f, nl), 3)
        c = ntuple(d -> Int(mod(gs[d] - st[d], nl)) + 1, 3)
        lv = DD.DLevel(l, st, lev.n, Array{Float64,3}(ZL.music_delta(lev, D)))
        t0 = time()
        res = il == 1 ? DD.deep_root(lv, L, c) : DD.deep_step(pr, plv, lv, L, c; padfrac)
        lg(@sprintf("  DeepDisp level %2d n=%s: %.1f s, rms delta(D=1) %.4e, rms T_trace-delta %.2e", l, string(lev.n), time() - t0, std(lv.δ), il == nlev ? maximum(abs, res.T[:, :, :, 1] .+ res.T[:, :, :, 2] .+ res.T[:, :, :, 3] .- lv.δ) : NaN))
        plv = lv; pr = res; GC.gc(false)
    end
    return plv, pr
end
tic("deepdisp"); lv, res = solve_levels(m, Dm, q_ref); toc("deepdisp"); DD.use_engine!(nothing); StreamFFT.report(eng)
lg("DeepDisp profile: ", join([@sprintf("%s %.1f", k, v) for (k, v) in sort(collect(DD.PROF))], "; "))
δ = lv.δ; T = res.T; n = size(δ)
tr = T[:, :, :, 1] .+ T[:, :, :, 2] .+ T[:, :, :, 3]
inner = (n[1]÷8+1:7n[1]÷8, n[2]÷8+1:7n[2]÷8, n[3]÷8+1:7n[3]÷8)
lg(@sprintf("tide check: trace(T) vs delta: max |tr T - delta| (inner 3/4) = %.3e, rms delta = %.4e, rms T_ij = %.4e", maximum(abs, tr[inner...] .- δ[inner...]), std(δ), std(T)))
# ---- growth tables (D(z) conventions: delta(D=1) = delta_MUSIC(z=200)/D+_MUSIC(200), so delta(k, z) = delta(D=1)(k) * Deff(k, z)); Deff = D+_MUSIC(200) * delta_m^CLASS(k, z)/delta_m^CLASS(k, 200)
bg, lt = load_lin13(); kk = [1.0, 10.0, 100.0, 1e3, 5e3, 1e4]; a_s = 1 / 201.0
zs = [200.0, 150.0, 100.0, 70.0, 50.0, 40.0, 30.0, 25.0, 20.0, 17.5, 15.0, 12.5, 10.0, 7.5, 5.0, 2.0, 0.0]
Dt = Matrix{Float64}(undef, length(zs), 1 + length(kk))
for (i, z) in enumerate(zs)
    Dt[i, 1] = ZL.lcdm_growth_ratio(z; Om=COSMO13.Omega_m)
    for (j, k) in enumerate(kk); Dt[i, j+1] = Dm * ZL.lin_T(lt, :m, k, 1 / (1 + z)) / ZL.lin_T(lt, :m, k, a_s); end
end
Ez = [ZL.lin_E(bg, 1 / (1 + z)) for z in zs]
outp = joinpath(wd, "search_patch.h5")
tic("write")
h5open(outp, "w") do f
    ch = (128, 128, 128)
    f["delta", chunk=ch] = Float32.(δ)
    for (q, nm) in enumerate(("T11", "T22", "T33", "T12", "T13", "T23")); f[nm, chunk=ch] = Float32.(T[:, :, :, q]); end
    a = HDF5.attributes(f)
    a["format"] = "vespa-p13b-search/1"
    a["description"] = "delta(D=1) = delta_MUSIC(z=200)/D+_MUSIC(200) and T_ij(D=1) = d_i d_j Phi, lap Phi = delta (trace T = delta), on the finest MUSIC2-deep patch; Julia order (x fastest); T from GPU DeepDisp, includes the tide of all coarser levels (harmonic outside field)"
    a["box_hMpc"] = L; a["box_exact_form"] = "2^14"; a["level"] = slevel; a["cell_hMpc"] = dxs; a["cell_exact_form"] = "2^(14 - level)"
    a["n"] = Int64.(collect(fin.n)); a["origin_idx"] = collect(Int64, st_true); a["origin_offset_cells"] = 0.5
    a["origin_note"] = "cell (i,j,k) (1-based, Julia) has its centre at x = (origin_idx + (i-1,j-1,k-1) + origin_offset) * cell_hMpc in the true box frame, mod box; origin_idx is an exact Int64 lattice index at `level`"
    a["centre_idx"] = Int64.(cidx); a["q_ref_hMpc"] = q_ref; a["levelmin"] = m.levelmin; a["levelmax"] = m.levelmax
    a["omega_m"] = COSMO13.Omega_m; a["omega_b"] = COSMO13.Omega_b; a["h"] = H13; a["A_s"] = COSMO13.A_s; a["n_s"] = COSMO13.nspec
    a["panphasia_descriptor"] = DESC13; a["zstart"] = ZSTART13; a["Dplus_music_zstart"] = Dm; a["transfer"] = tfmode == "internal" ? "MUSIC2 internal CLASS (ztarget = zstart = 200)" : "camb_file from CLASS delta_m(z=200)"
    a["rho_m_hMsun_per_Mpc3"] = RHO_M; a["created"] = string(now()); a["axis_order"] = "x,y,z (Julia column-major; h5py shape is reversed)"
    a["T_components"] = "T11 T22 T33 T12 T13 T23 as separate datasets"
    g = create_group(f, "growth")
    g["z"] = zs; g["D_lcdm_zero_radiation"] = Dt[:, 1]; g["k_hMpc"] = kk; g["Deff_allmatter_class"] = Dt[:, 2:end]; g["E"] = Ez
    HDF5.attributes(g)["D_lcdm_zero_radiation"] = "D+(z)/D+(0), matter+Lambda (MUSIC ZeroRadiation growth); D+(200) = Dplus_music_zstart"
    HDF5.attributes(g)["Deff_allmatter_class"] = "(nz, nk): Dplus_music_zstart * delta_m^CLASS(k,z)/delta_m^CLASS(k,200): delta(k,z) = delta(D=1)(k) * Deff(k,z); delta_m = Omega-weighted CDM+baryons, CLASS synchronous gauge, radiation-aware"
end
toc("write"); lg("wrote ", outp, @sprintf("  (%.1f GB)", filesize(outp) / 2^30))
# ---- placeholder target: densest top-hat smoothed peak at R_L(1e6 Msun) in the inner part of the patch
RL = rl_of_mass(1e6)
tic("peak")
dk = rfft(Array{Float32}(δ)); kx = rfftfreq(n[1], 1.0) .* (2π / dxs); ky = fftfreq(n[2], 1.0) .* (2π / dxs); kz = fftfreq(n[3], 1.0) .* (2π / dxs)   # rfft halves axis 1
W(x) = x < 1e-3 ? 1.0f0 : Float32(3 * (sin(x) - x * cos(x)) / x^3)
Threads.@threads for iz in axes(dk, 3)
    for iy in axes(dk, 2), ix in axes(dk, 1); dk[ix, iy, iz] *= W(sqrt(kx[ix]^2 + ky[iy]^2 + kz[iz]^2) * RL); end
end
sm = irfft(dk, n[1]); dk = nothing
marg = ceil(Int, (3 * RL * 4) / dxs) + 16
msk = (marg+1:n[1]-marg, marg+1:n[2]-marg, marg+1:n[3]-marg)
sub = view(sm, msk...); imx = argmax(sub); ipk = Tuple(imx) .+ marg
dpk = sm[ipk...]
# sigma(R_L) of the universe from the CLASS delta_m(z=200) transfer: sigma^2(R) = int dlnk A_s (k/kp)^(ns-1) T(k)^2 W^2(kR), delta at z=200 -> /D+_MUSIC(200) for D=1
kt = exp.(lt.lnk[:m]); Tm = ZL.lin_T.(Ref(lt), :m, kt, a_s)
Δ2(k, T) = COSMO13.A_s * (k / (0.05 / H13))^(COSMO13.nspec - 1) * T^2
function sigma_R(R)
    s = 0.0
    for i in 1:length(kt)-1
        f1 = Δ2(kt[i], Tm[i]) * W(kt[i] * R)^2; f2 = Δ2(kt[i+1], Tm[i+1]) * W(kt[i+1] * R)^2
        s += 0.5 * (f1 + f2) * log(kt[i+1] / kt[i])
    end
    sqrt(s) / Dm
end
sig = sigma_R(RL); sig_patch = std(sub)
toc("peak")
cen = ((st_true .+ collect(ipk) .- 1) .+ 0.5) .* dxs
lg(@sprintf("R_L(1e6 Msun) = %.4f kpc/h (%.2f finest cells); sigma(R_L) of the universe at D=1 = %.4f, patch rms of the smoothed field = %.4f (patch is a finite sample)", RL * 1e3, RL / dxs, sig, sig_patch))
lg(@sprintf("PLACEHOLDER target: densest R_L-smoothed peak: delta(D=1) = %.4f = %.2f sigma(R_L), patch index %s, true lattice index at level %d: %s, q = %s h^-1Mpc", dpk, dpk / sig, string(ipk), slevel, string(st_true .+ collect(ipk) .- 1), string(round.(cen, digits=6))))
open(joinpath(wd, "placeholder_target.toml"), "w") do io
    TOML.print(io, Dict("rule" => "global maximum of the top-hat (R_L(1e6 Msun)) smoothed delta(D=1) in the search patch, excluding a margin", "R_L_hMpc" => RL, "delta_peak_D1" => Float64(dpk), "nu_sigma" => Float64(dpk / sig), "sigma_RL" => sig,
                         "lattice_idx_level" => slevel, "lattice_idx" => st_true .+ collect(ipk) .- 1, "q_hMpc" => cen, "patch_idx" => collect(ipk), "search_dx" => dxs))
end
lg(@sprintf("search stage done in %.1f s wall (%.2f h)", time() - T0, (time() - T0) / 3600))
