# WP-F: MUSIC2 + PANPHASIA unigrid delta run (CLASS transfer, Planck2018EE+BAO+SN, A_s normalisation).
# usage: julia --project=. music_run.jl <name> <levelmax> <zstart> [box=2.0]
# Runs MUSIC in a fresh child process with a watchdog (in-process PANPHASIA runs occasionally hang).
using MusicLib
const SCRATCH = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpF"
const DESC = MusicLib.panphasia_descriptor(level=10, origin=(300, 512, 700), side=1, name="VESPA_MINIHALO_SCOUT")

function _run_inproc(name, lev, zstart, box, nthreads)
    wd = joinpath(SCRATCH, name); mkpath(wd)
    out = joinpath(wd, "ic.hdf5")
    spec = MusicSpec(; music_cosmology("Planck2018EE+BAO+SN")..., boxlength=box, zstart=zstart,
                     levelmin=lev, levelmax=lev, rng=:panphasia, panphasia_descriptor=DESC,
                     format=:generic, filename="ic.hdf5", use_2LPT=false)
    conf = joinpath(wd, "music.conf")
    MusicLib.write_config(spec, conf; filename=out, numthreads=nthreads)
    MusicLib.set_threads!(nthreads)
    rc = MusicLib.music_generate_in(conf, wd)
    rc == 0 || error("MUSIC failed rc=$rc: " * MusicLib.last_error())
end

function run_music(name, lev, zstart, box; nthreads=32)
    out = joinpath(SCRATCH, name, "ic.hdf5")
    isfile(out) && return out
    code = "include($(repr(@__FILE__))); _run_inproc($(repr(name)),$lev,$zstart,$box,$nthreads)"
    for attempt in 1:3
        p = run(pipeline(`$(Base.julia_cmd()) --project=$(@__DIR__) -e $code`, stdout=joinpath(SCRATCH, "$(name).out"), stderr=joinpath(SCRATCH, "$(name).err")); wait=false)
        t0 = time()
        while process_running(p) && time() - t0 < 1800; sleep(1); end
        if process_running(p); kill(p); wait(p); @warn "MUSIC run $name hung; retrying" attempt; continue; end
        isfile(out) && success(p) && return out
    end
    error("MUSIC run $name failed")
end

if abspath(PROGRAM_FILE) == @__FILE__
    name, lev, z = ARGS[1], parse(Int, ARGS[2]), parse(Float64, ARGS[3])
    box = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : 2.0
    println(run_music(name, lev, z, box))
end
