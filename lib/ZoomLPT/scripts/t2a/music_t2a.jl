# T2a / WP-G step 1: MUSIC2 + PANPHASIA unigrid 256^3 (L = 500 h^-1 Mpc, 1LPT, format=generic),
# Planck 2018 EE+BAO+SN, sigma_8 = 0.8102 normalisation; writes delta(D=1) to HDF5 with provenance.
# usage: julia -t 32 --project=<env> music_t2a.jl [transfer=CLASS|eisenstein]
using MusicLib, ZoomLPT, HDF5, Dates
include(joinpath(@__DIR__, "common.jl"))
const TRANSFER = length(ARGS) >= 1 ? ARGS[1] : "CLASS"
const ZSTART_MUSIC = 49.0

function _run_inproc(name, transfer, nthreads)
    wd = joinpath(WG, name); mkpath(wd)
    out = joinpath(wd, "ic.hdf5")
    cosmo = music_cosmology("Planck2018EE+BAO+SN"; normalization = 0.8102)
    cosmo = merge(cosmo, (; transfer = transfer))
    spec = MusicSpec(; cosmo..., boxlength = L_BOX, zstart = ZSTART_MUSIC, levelmin = 8, levelmax = 8,
                     rng = :panphasia, panphasia_descriptor = DESCRIPTOR,
                     format = :generic, filename = "ic.hdf5", use_2LPT = false)
    conf = joinpath(wd, "music.conf")
    MusicLib.write_config(spec, conf; filename = out, numthreads = nthreads)
    MusicLib.set_threads!(nthreads)
    rc = MusicLib.music_generate_in(conf, wd)
    rc == 0 || error("MUSIC failed rc=$rc: " * MusicLib.last_error())
end

function run_music(name, transfer; nthreads = 32)
    out = joinpath(WG, name, "ic.hdf5")
    isfile(out) && return out
    code = "include($(repr(@__FILE__))); _run_inproc($(repr(name)), $(repr(transfer)), $nthreads)"
    for attempt in 1:3
        p = run(pipeline(`$(Base.julia_cmd()) --project=$(Base.active_project()) -t $nthreads -e $code`,
                         stdout = joinpath(WG, "$(name).out"), stderr = joinpath(WG, "$(name).err")); wait = false)
        t0 = time()
        while process_running(p) && time() - t0 < 1800; sleep(1); end
        if process_running(p); kill(p); wait(p); @warn "MUSIC run $name hung; retrying" attempt; continue; end
        isfile(out) && success(p) && return out
    end
    error("MUSIC run $name failed")
end

if abspath(PROGRAM_FILE) == @__FILE__
    # a run with the full pipeline arguments is invoked by the child via _run_inproc; here the driver
    name = MUSIC_NAME
    t = @elapsed ic = run_music(name, TRANSFER)
    @printf "MUSIC done in %.0f s: %s\n" t ic
    wd = joinpath(WG, name)
    logf = joinpath(wd, "music.conf_log.txt")
    DM = music_dplus_start(logf)
    m = read_music_generic(ic; boxlength = L_BOX, fields = [:delta])
    rho = music_level(m, m.levelmin).fields[:delta]
    delta = music_delta(music_level(m, m.levelmin), DM)       # delta(D = 1) = rho / D+_MUSIC(z_start)
    @printf "N=%s  D+_MUSIC(zstart)=%.7f  rms delta(D=1) per cell=%.5f  mean=%.2e\n" size(delta) DM sqrt(sum(abs2, delta) / length(delta)) sum(delta) / length(delta)
    conftxt = read(joinpath(wd, "music.conf"), String)
    logtxt = read(logf, String)
    out = joinpath(WG, "delta_L500_N256.h5")
    h5open(out, "w") do f
        f["delta"] = Array{Float64}(delta)
        g = attrs(f)
        g["description"] = "linear delta at D=1 (rho_MUSIC(z_start)/D+_MUSIC(z_start)), cell-centred, lattice (i-1+1/2)h"
        g["L"] = L_BOX; g["N"] = NP; g["Omega_m"] = 0.3099
        g["panphasia_descriptor"] = DESCRIPTOR
        g["transfer"] = TRANSFER; g["sigma_8"] = 0.8102; g["zstart_music"] = ZSTART_MUSIC
        g["Dplus_start_music"] = DM
        g["music_conf"] = conftxt; g["music_log"] = logtxt
        g["music_build_info"] = string(MusicLib.build_info())
        g["created"] = string(now())
    end
    println("wrote ", out)
end
