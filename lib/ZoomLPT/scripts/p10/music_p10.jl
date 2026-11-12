# WP-L step 1: MUSIC2 + PANPHASIA unigrid 512^3, L = 1 h^-1 Mpc, 1LPT, format=generic, Planck 2018 EE+BAO+SN, CLASS, sigma_8 = 0.8102,
# ZeroRadiation = yes.  Writes delta(D=1) = rho/D+_MUSIC(zstart) to WL/delta_P10_N1024.h5 with provenance.
# usage: julia -t 16 --project=lib/ZoomLPT/scripts/p10 music_t4.jl
using MusicLib, ZoomLPT, HDF5, Dates
include(joinpath(@__DIR__, "common10.jl"))
const ZSTART_MUSIC = ZSTART_PM

function _run_inproc(name, nthreads)
    wd = joinpath(WL, name); mkpath(wd)
    out = joinpath(wd, "ic.hdf5")
    cosmo = music_cosmology("Planck2018EE+BAO+SN"; normalization = SIGMA8)
    cosmo = merge(cosmo, (; transfer = "CLASS"))
    spec = MusicSpec(; cosmo..., boxlength = L_BOX, zstart = ZSTART_MUSIC, levelmin = 10, levelmax = 10,
                     rng = :panphasia, panphasia_descriptor = DESCRIPTOR, zero_radiation = true,
                     format = :generic, filename = "ic.hdf5", use_2LPT = false)
    conf = joinpath(wd, "music.conf")
    MusicLib.write_config(spec, conf; filename = out, numthreads = nthreads)
    MusicLib.set_threads!(nthreads)
    rc = MusicLib.music_generate_in(conf, wd)
    rc == 0 || error("MUSIC failed rc=$rc: " * MusicLib.last_error())
end

function run_music(name; nthreads = 16)
    out = joinpath(WL, name, "ic.hdf5")
    isfile(out) && return out
    code = "include($(repr(@__FILE__))); _run_inproc($(repr(name)), $nthreads)"
    for attempt in 1:3
        p = run(pipeline(`$(Base.julia_cmd()) --project=$(Base.active_project()) -t $nthreads -e $code`,
                         stdout = joinpath(WL, "$(name).out"), stderr = joinpath(WL, "$(name).err")); wait = false)
        t0 = time()
        while process_running(p) && time() - t0 < 3600; sleep(1); end
        if process_running(p); kill(p); wait(p); @warn "MUSIC run $name hung; retrying" attempt; continue; end
        isfile(out) && success(p) && return out
    end
    error("MUSIC run $name failed")
end

if abspath(PROGRAM_FILE) == @__FILE__
    t = @elapsed ic = run_music(MUSIC_NAME)
    @printf "MUSIC done in %.0f s: %s\n" t ic
    wd = joinpath(WL, MUSIC_NAME)
    logf = joinpath(wd, "music.conf_log.txt")
    conftxt = read(joinpath(wd, "music.conf"), String)
    occursin(r"ZeroRadiation\s*=\s*yes", conftxt) || error("config does not contain ZeroRadiation = yes")
    DM = music_dplus_start(logf)
    m = read_music_generic(ic; boxlength = L_BOX, fields = [:delta])
    delta = music_delta(music_level(m, m.levelmin), DM)       # delta(D = 1) = rho / D+_MUSIC(z_start)
    Dzl = ZoomLPT.growth_D(1 / (1 + ZSTART_MUSIC); Ωm = OMEGA_M)
    @printf "N=%s  D+_MUSIC(zstart)=%.8f  ZoomLPT growth_D(zstart)=%.8f  ratio=%.6f  rms delta(D=1)=%.5f  mean=%.2e\n" size(delta) DM Dzl DM / Dzl sqrt(sum(abs2, delta) / length(delta)) sum(delta) / length(delta)
    logtxt = read(logf, String)
    out = joinpath(WL, "delta_P10_N1024.h5")
    h5open(out, "w") do f
        f["delta"] = Array{Float64}(delta)
        g = attrs(f)
        g["description"] = "linear delta at D=1 (rho_MUSIC(z_start)/D+_MUSIC(z_start)), cell-centred, lattice (i-1+1/2)h; MUSIC2 ZeroRadiation = yes"
        g["L"] = L_BOX; g["N"] = NP; g["Omega_m"] = OMEGA_M
        g["panphasia_descriptor"] = DESCRIPTOR
        g["transfer"] = "CLASS"; g["sigma_8"] = SIGMA8; g["zstart_music"] = ZSTART_MUSIC; g["zero_radiation"] = 1
        g["Dplus_start_music"] = DM; g["growth_D_ZoomLPT_zstart"] = Dzl
        g["music_conf"] = conftxt; g["music_log"] = logtxt
        g["music_build_info"] = string(MusicLib.build_info())
        g["created"] = string(now())
    end
    println("wrote ", out)
end
