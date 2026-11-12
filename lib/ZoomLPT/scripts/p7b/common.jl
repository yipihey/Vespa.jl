# P7b common: CLASS (Newtonian gauge, patched) transfer tables, MUSIC2-deep camb_file writers and runner.
# Conventions (see docs/zoomlpt/reports/P7b_twofluid_ics.md):
#   CLASS d_x < 0 for R > 0, so MUSIC's field is F_dX = -d_X (global phase flip: Gaussian-symmetric).  theta_x (CLASS t_x, 1/Mpc) is fed as G_x = +t_x,
#   v_x[km/s] = (c/h) * psi[G_x]  with psi the DeepDisp/MUSIC displacement operator (div psi[g] = -g, lengths Mpc/h).
using Printf, Statistics
const P7B_ROOT = "/zpool/nvme/data/tabel_scratch/deepzoom/p7b"
const CLASSDIR = joinpath(P7B_ROOT, "class")
const MUSIC_EXE = "/zpool/nvme/data/tabel_scratch/deepzoom/p1/build-deep/MUSIC"
const CLIGHT = 299792.458                      # km/s
const COSMO = (; Omega_m=0.3099, Omega_L=0.6901, Omega_b=0.048891054, H0=67.742, h=0.67742, sigma_8=0.8102, n_s=0.96822, Tcmb=2.7255)
const AS_CLASS = 2.108e-9; const KPIV = 0.05   # A_s fitted to sigma8 = 0.8102 (class/as), pivot 1/Mpc
const CLASS_Z = [1500, 1400, 1300, 1200, 1100, 1000, 900, 800, 700, 600, 500, 400, 300, 200, 150, 100, 70, 50, 30, 20]
const DESC_U128 = "[Panph1,L3,(3,5,5),S2,CH-999,VESPA_P4A_U128]"

"CLASS tk table at redshift z (one of CLASS_Z): NamedTuple of columns, k in h/Mpc."
function read_class(z)
    i = findfirst(==(Int(round(z))), CLASS_Z); i === nothing && error("z=$z not in CLASS_Z")
    rows = [parse.(Float64, split(l)) for l in eachline(joinpath(CLASSDIR, "newt_z$(i)_tk.dat")) if !startswith(l, "#") && !isempty(strip(l))]
    A = reduce(hcat, rows)'
    (; k=A[:, 1], dg=A[:, 2], db=A[:, 3], dc=A[:, 4], dm=A[:, 7], phi=A[:, 8], psi=A[:, 9], tg=A[:, 10], tb=A[:, 11], tc=A[:, 12], z=Float64(z))
end

"Dimensionless curvature power A_s (k/kp)^(ns-1) at k [h/Mpc]."
PR(kh) = AS_CLASS * (kh * COSMO.h / KPIV)^(COSMO.n_s - 1)

"Write a MUSIC camb_file. Each argument is a vector over cl.k of the FIELD transfer already in 'd-like' units; stored as X/k^2 (k in h/Mpc)."
function write_tf(path, k; c2, c3, c7, c11=ones(length(k)), c12=ones(length(k)))
    open(path, "w") do io
        println(io, "# P7b camb_file: k[h/Mpc] c2=T_cdm c3=T_b c7=T_tot c11/c12=velocity columns; each = X(k)/k^2 (CLASS Newtonian gauge, normalized to R=1)")
        for i in eachindex(k)
            @printf(io, "%.12e %.12e %.12e 1 1 1 %.12e 1 1 1 %.12e %.12e 1\n", k[i], c2[i] / k[i]^2, c3[i] / k[i]^2, c7[i] / k[i]^2, c11[i] / k[i]^2, c12[i] / k[i]^2)
        end
    end
end

"Matter-weighted field transfer used as MUSIC's col 7 (sigma_8 normalisation reference; identical in every run so one amplitude calibration serves all)."
ftot(cl) = (-(COSMO.Omega_m - COSMO.Omega_b) .* cl.dc .- COSMO.Omega_b .* cl.db) ./ COSMO.Omega_m

function music_conf(wd; zstart, levelmin, levelmax, tf, sigma8, descriptor=DESC_U128, boxlength=128.0, ref_center=nothing, ref_extent=nothing,
                    padding=16, baryons=true, rng=:panphasia, seed=12345, threads=16)
    mkpath(wd)
    lines = String["[execution]", "NumThreads = $threads", "", "[setup]", "boxlength = $boxlength", "zstart = $zstart", "levelmin = $levelmin", "levelmin_TF = $levelmin", "levelmax = $levelmax"]
    if levelmax > levelmin
        push!(lines, "padding = $padding", "overlap = 4", "ref_center = $(join(ref_center, ","))", "ref_extent = $(join(ref_extent, ","))", "align_top = no")
    end
    append!(lines, ["baryons = $(baryons ? "yes" : "no")", "use_2LPT = no", "use_LLA = no", "", "[cosmology]", "transfer_file = $tf",
        "Omega_m = $(COSMO.Omega_m)", "Omega_L = $(COSMO.Omega_L)", "Omega_b = $(COSMO.Omega_b)", "H0 = $(COSMO.H0)", "sigma_8 = $sigma8", "n_s = $(COSMO.n_s)", "nspec = $(COSMO.n_s)",
        "w_0 = -1.0", "w_a = 0.0", "transfer = camb_file", "Tcmb = $(COSMO.Tcmb)", "ZeroRadiation = yes", "", "[random]"])
    if rng === :panphasia
        append!(lines, ["generator = PANPHASIA", "descriptor = $descriptor"])
    else
        append!(lines, ["seed[$levelmin] = $seed"])
        for l in levelmin+1:levelmax; push!(lines, "seed[$l] = $(seed + l)"); end
    end
    append!(lines, ["", "[output]", "format = generic", "filename = $(joinpath(wd, "ic.hdf5"))", "", "[poisson]", "accuracy = 1e-5", "pre_smooth = 3", "post_smooth = 3", "smoother = gs", "laplace_order = 6", "grad_order = 6"])
    conf = joinpath(wd, "music.conf"); write(conf, join(lines, "\n") * "\n"); conf
end

music_busy() = any(l -> !occursin("pgrep", l) && !isempty(strip(l)), split(read(ignorestatus(`pgrep -u tabel -fa "MUSIC|music_capi|class"`), String), '\n') |> x -> filter(l -> !occursin("claude", l) && !occursin("pgrep", l) && (occursin("MUSIC", l) || occursin("classsrc", l) || occursin("/class ", l)), x))

"Run MUSIC2-deep (one at a time) in wd; returns hdf5 path."
function run_music(conf; force=false)
    wd = dirname(conf); out = joinpath(wd, "ic.hdf5")
    isfile(out) && !force && return out
    while music_busy(); @info "MUSIC/CLASS busy, waiting"; sleep(20); end
    p = run(pipeline(setenv(Cmd(`$MUSIC_EXE $conf`; dir=wd), merge(ENV, Dict("OMP_NUM_THREADS" => "16"))), stdout=joinpath(wd, "stdout.txt"), stderr=joinpath(wd, "stderr.txt")); wait=false)
    t0 = time(); while process_running(p) && time() - t0 < 5400; sleep(2); end
    process_running(p) && (kill(p); error("MUSIC hung in $wd"))
    isfile(out) || error("MUSIC failed; see $wd/stderr.txt")
    out
end

# ---------------------------------------------------------------------------------------------------------------------------------
# amplitude calibration: MUSIC's pnorm/D+ convention is bypassed empirically.  A 128^3 unigrid run with the species tables gives
# r = P_meas/P_pred(CLASS, A_s) for delta_cdm; sigma_8(cal) = 0.8102/sqrt(r) makes the fields carry the CLASS amplitude exactly.
using HDF5, FFTW
const NB_GHOST = 4
read_level(path, name; nb=NB_GHOST) = h5open(f -> permutedims(read(f[name]), (3, 2, 1)), path)[nb+1:end-nb, nb+1:end-nb, nb+1:end-nb]
function interp_log(k, y, kk)
    j = clamp(searchsortedlast(k, kk), 1, length(k) - 1); t = (log(kk) - log(k[j])) / (log(k[j+1]) - log(k[j])); y[j] * (1 - t) + y[j+1] * t
end
"Shell-summed power (Mpc/h)^3 of a periodic cube F of side L: returns Dict shell => (sum P, count, sum k)."
function shell_power(F, L)
    n = size(F, 1); kf = 2π / L; kg = [i <= n ÷ 2 ? i : i - n for i in 0:n-1]; Fk = fft(F); P = Dict{Int,Vector{Float64}}()
    for c in CartesianIndices(F)
        kk = kf * sqrt(kg[c[1]]^2 + kg[c[2]]^2 + kg[c[3]]^2); kk == 0 && continue
        v = get!(P, round(Int, kk / kf), zeros(3)); v[1] += abs2(Fk[c]) * (L / n^2)^3; v[2] += 1; v[3] += kk
    end
    P
end
function calibrate_sigma8(zstart; force=false)
    cache = joinpath(P7B_ROOT, "cal", "sigma8cal_z$(Int(zstart)).txt")
    isfile(cache) && !force && return parse(Float64, strip(read(cache, String)))
    cl = read_class(zstart); wd = joinpath(P7B_ROOT, "cal", "u7_z$(Int(zstart))")
    tf = joinpath(P7B_ROOT, "cal", "tf_A_z$(Int(zstart)).txt")
    write_tf(tf, cl.k; c2=-cl.dc, c3=-cl.db, c7=ftot(cl), c11=cl.tc, c12=cl.tb)
    out = run_music(music_conf(wd; zstart, levelmin=7, levelmax=7, tf, sigma8=COSMO.sigma_8); force)
    P = shell_power(read_level(out, "level_007_DM_rho"), 128.0); num = 0.0; den = 0.0
    for s in 3:40
        v = P[s]; km = v[3] / v[2]; num += v[1]; den += v[2] * 2π^2 * PR(km) * interp_log(cl.k, -cl.dc, km)^2 / km^3
    end
    s8 = COSMO.sigma_8 / sqrt(num / den); write(cache, string(s8)); s8
end
