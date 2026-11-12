# P8 common: cosmology of the P7a CLASS tables (h = 0.677, Omega_b = 0.0489, Omega_cdm = 0.2596, A_s = 2.1e-9, n_s = 0.9665, pivot 0.05/Mpc), MUSIC2-deep conf writer / runner, helpers.
using Printf, Statistics
const P8ROOT = "/zpool/nvme/data/tabel_scratch/deepzoom/p8"
const MUSIC_EXE = "/zpool/nvme/data/tabel_scratch/deepzoom/p1/build-deep/MUSIC"
const C8 = (; Omega_m=0.3085, Omega_L=0.6915, Omega_b=0.0489, Omega_c=0.2596, h=0.677, H0=67.7, n_s=0.9665, A_s=2.1e-9, kp=0.05, Tcmb=2.7255)
const DESC_MICROHALO = "[Panph1,L2,(1,2,1),S1,CH-999,VESPA_MICROHALO_1]"      # MusicLib.panphasia_descriptor(level=2, origin=(1,2,1), side=1, name="VESPA_MICROHALO_1")
const BOX8 = 1024.0                                                            # h^-1 Mpc
Δ_R(k) = C8.A_s * (k * C8.h / C8.kp)^(C8.n_s - 1)                              # dimensionless curvature power, k in h/Mpc
W_th(x) = x < 1e-3 ? 1.0 : 3 * (sin(x) - x * cos(x)) / x^3

"MUSIC conf (generic output, CDM only, camb_file)."
function music_conf8(wd; zstart=1000.0, levelmin=7, levelmax, tf, sigma8, descriptor=DESC_MICROHALO, boxlength=BOX8, ref_center=nothing, ref_extent=nothing, padding=16, lpt2=false, threads=16, rng=:panphasia, seed=777)
    mkpath(wd)
    ln = String["[execution]", "NumThreads = $threads", "", "[setup]", "boxlength = $boxlength", "zstart = $zstart", "levelmin = $levelmin", "levelmin_TF = $levelmin", "levelmax = $levelmax", "dc_fix = yes"]
    if levelmax > levelmin
        push!(ln, "padding = $padding", "overlap = 4", "ref_center = $(join(ref_center, ","))", "ref_extent = $(join(ref_extent, ","))", "align_top = no")
    end
    append!(ln, ["baryons = no", "use_2LPT = $(lpt2 ? "yes" : "no")", "use_LLA = no", "", "[cosmology]", "transfer_file = $tf",
        "Omega_m = $(C8.Omega_m)", "Omega_L = $(C8.Omega_L)", "Omega_b = $(C8.Omega_b)", "H0 = $(C8.H0)", "sigma_8 = $sigma8", "n_s = $(C8.n_s)", "nspec = $(C8.n_s)",
        "w_0 = -1.0", "w_a = 0.0", "transfer = camb_file", "Tcmb = $(C8.Tcmb)", "ZeroRadiation = yes", "", "[random]"])
    if rng === :panphasia
        append!(ln, ["generator = PANPHASIA", "descriptor = $descriptor"])
    else
        append!(ln, ["seed[$levelmin] = $seed"]); for l in levelmin+1:levelmax; push!(ln, "seed[$l] = $(seed + l)"); end
    end
    append!(ln, ["", "[output]", "format = generic", "filename = $(joinpath(wd, "ic.hdf5"))", "", "[poisson]", "accuracy = 1e-5", "pre_smooth = 3", "post_smooth = 3", "smoother = gs", "laplace_order = 6", "grad_order = 6"])
    conf = joinpath(wd, "music.conf"); write(conf, join(ln, "\n") * "\n"); conf
end
music_busy() = any(l -> (occursin("MUSIC", l) || occursin("classsrc", l) || occursin("/class ", l)) && !occursin("claude", l) && !occursin("pgrep", l), split(read(ignorestatus(`pgrep -u tabel -fa "MUSIC|music_capi|class"`), String), '\n'))
function run_music8(conf; force=false)
    wd = dirname(conf); out = joinpath(wd, "ic.hdf5")
    isfile(out) && !force && return out
    while music_busy(); @info "MUSIC/CLASS busy, waiting"; sleep(20); end
    p = run(pipeline(setenv(Cmd(`$MUSIC_EXE $conf`; dir=wd), merge(ENV, Dict("OMP_NUM_THREADS" => "16"))), stdout=joinpath(wd, "stdout.txt"), stderr=joinpath(wd, "stderr.txt")); wait=false)
    t0 = time(); while process_running(p) && time() - t0 < 5400; sleep(2); end
    process_running(p) && (kill(p); error("MUSIC hung in $wd"))
    isfile(out) || error("MUSIC failed; see $wd/stderr.txt")
    out
end
