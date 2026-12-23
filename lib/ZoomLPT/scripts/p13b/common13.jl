# P13b common: the 16384 h^-1Mpc PANPHASIA universe, Planck 2018 (MusicLib.music_cosmology), CLASS transfer at z = 200 (A_s), MUSIC2-deep conf writer / runner.
using Printf, Statistics, Random
using MusicLib
const P13ROOT = get(ENV, "P13ROOT", "/zpool/nvme/data/tabel_scratch/deepzoom/p13b")
const SIBLINGS13 = normpath(joinpath(@__DIR__, "..", "..", "..", "..", ".."))        # the directory that holds Vespa.jl, music, Music.jl, ...
const MUSIC_EXE = get(ENV, "VESPA_MUSIC_EXE", joinpath(SIBLINGS13, "music", "build", "MUSIC"))      # branch music2-deep or music2-deep-gpuref, CLASS + PANPHASIA linked
const BOX13 = 16384.0                                    # h^-1 Mpc = 2^14 (Tom: "factors of two"; 16192 was a typo)
const ZSTART13 = 200.0
const COSMO13 = MusicLib.music_cosmology("Planck2018EE+BAO+SN")      # A_s normalisation, transfer = "CLASS"
const H13 = COSMO13.H0 / 100
const RHO_CRIT_HMSUN = 2.77536627e11                      # h^2 Msun / Mpc^3
const RHO_M = RHO_CRIT_HMSUN * COSMO13.Omega_m            # comoving mean matter density, h^2 Msun/Mpc^3
cellmass_hMsun(level; L=BOX13) = RHO_M * (L / 2.0^level)^3            # Msun/h
rl_of_mass(M_Msun) = cbrt(3 * (M_Msun * H13) / (4π * RHO_M))           # Lagrangian radius [h^-1 Mpc] of M [Msun] (physical Msun -> Msun/h)

# ---- the PANPHASIA descriptor (rule: seeded draw of the S1 cube at level 12, rejecting cubes that overlap any earlier Vespa universe)
const DESC_LEVEL13 = 12
const DESC_SEED13 = 13013
const EARLIER13 = [(2, (1, 2, 1), 1), (9, (211, 347, 431), 1), (8, (101, 177, 43), 1), (9, (97, 13, 201), 1), (10, (379, 641, 187), 1), (3, (3, 5, 5), 2), (9, (53, 81, 107), 1), (10, (300, 512, 700), 1), (16, (31250, 23438, 39063), 12)]
function overlaps13(L, o, side)               # does the S1 cube at (L, o) intersect an earlier cube (Lp, op, S)?
    for (Lp, op, S) in EARLIER13
        if Lp <= L
            f = 2^(L - Lp); all(d -> o[d] >= op[d] * f && o[d] < (op[d] + S) * f, 1:3) && return true
        else
            f = 2^(Lp - L); all(d -> (o[d] * f) < (op[d] + S) && (o[d] + 1) * f > op[d], 1:3) && return true
        end
    end
    return false
end
function pick_descriptor13()
    rng = MersenneTwister(DESC_SEED13)
    while true
        o = Tuple(rand(rng, 0:2^DESC_LEVEL13-1, 3))
        overlaps13(DESC_LEVEL13, o, 1) || return MusicLib.panphasia_descriptor(level=DESC_LEVEL13, origin=o, side=1, name="VESPA_P13_L16384")
    end
end
const DESC13 = pick_descriptor13()

"""MUSIC conf (generic output, all matter / baryons = no, CLASS transfer at z_target = z_start = 200, A_s, ZeroRadiation = yes).  Written by MusicLib.write_config, plus `dc_fix = yes` (P1)."""
function music_conf13(wd; levelmin, levelmax, ref_center=nothing, ref_extent=nothing, padding=16, lpt2=false, threads=16, boxlength=BOX13, zstart=ZSTART13, descriptor=DESC13, ztarget=zstart, tf=nothing, sigma8=nothing)
    mkpath(wd)
    iszoom = levelmax > levelmin
    cosmo = tf === nothing ? COSMO13 : merge(COSMO13, (; transfer="camb_file", sigma_8=Float64(sigma8), A_s=nothing))      # camb_file route: sigma_8 normalisation (the file carries the z = 200 shape)
    spec = MusicLib.MusicSpec(; cosmo..., boxlength, zstart, levelmin, levelmin_TF=levelmin, levelmax, rng=:panphasia, panphasia_descriptor=descriptor, zero_radiation=true, ztarget,
                              format=:generic, filename="ic.hdf5", use_2LPT=lpt2, padding, overlap=4, align_top=false, baryons=false,
                              ref_center=iszoom ? Tuple(Float64.(ref_center)) : (0.5, 0.5, 0.5), ref_extent=iszoom ? Tuple(Float64.(ref_extent)) : (0.2, 0.2, 0.2))
    conf = joinpath(wd, "music.conf")
    MusicLib.write_config(spec, conf; filename=joinpath(wd, "ic.hdf5"), numthreads=threads)
    txt = read(conf, String)
    tf === nothing || (txt = replace(txt, r"(transfer\s*=\s*camb_file\n)" => SubstitutionString("\\1transfer_file = $(tf)\n")))
    occursin("dc_fix", txt) || (txt = replace(txt, r"(\[setup\]\n)" => s"\1dc_fix       = yes\n"))
    write(conf, txt); return conf
end
music_busy() = get(ENV, "VESPA_MUSIC_NOWAIT", "0") != "1" && any(l -> (occursin("MUSIC", l) || occursin("classsrc", l) || occursin("/class ", l) || occursin("music_capi", l)) && !occursin("claude", l) && !occursin("pgrep", l), split(read(ignorestatus(`pgrep -u $(ccall(:getuid, Cuint, ())) -fa "MUSIC|music_capi|class"`), String), '\n'))
function run_music13(conf; force=false, timeout=7200, threads=16)
    wd = dirname(conf); out = joinpath(wd, "ic.hdf5")
    isfile(out) && !force && return out
    while music_busy(); @info "MUSIC/CLASS busy, waiting"; sleep(30); end
    p = run(pipeline(setenv(Cmd(`$MUSIC_EXE $conf`; dir=wd), merge(ENV, Dict("OMP_NUM_THREADS" => string(threads)))), stdout=joinpath(wd, "stdout.txt"), stderr=joinpath(wd, "stderr.txt")); wait=false)
    t0 = time(); while process_running(p) && time() - t0 < timeout; sleep(2); end
    process_running(p) && (kill(p); error("MUSIC hung in $wd"))
    isfile(out) || error("MUSIC failed; see $wd/stderr.txt and stdout.txt")
    out
end
