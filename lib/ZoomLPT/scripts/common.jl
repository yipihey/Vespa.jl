# Shared helpers for the WP-C scripts. Run from lib/ZoomLPT:
#   ~/.juliaup/bin/julia -t 16 --project=scripts scripts/<script>.jl
using MusicLib
const SCRATCH = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpC"
const DESC = "[Panph1,L16,(31250,23438,39063),S12,CH1050187043,EAGLE_L0100_VOL1]"
const BOX = 100.0
const ZSTART = 50.0
mkpath(SCRATCH)

"""Generate (cached) one MUSIC2 generic-format run; returns path of the HDF5. `name` is also the workdir."""
function _run_music_inproc(name; levelmin, levelmax=levelmin, lpt2=false, transfer="eisenstein",
                   extra::Dict=Dict(), force=false, ref_extent=(0.2,0.2,0.2), ref_center=(0.5,0.5,0.5),
                   sigma_8=0.8159, box=BOX, desc=DESC, padding=8, transfer_file="")
    wd = joinpath(SCRATCH, name)
    out = joinpath(wd, "ic.hdf5")
    isfile(out) && !force && return out
    mkpath(wd)
    spec = MusicSpec(boxlength=box, zstart=ZSTART, levelmin=levelmin, levelmax=levelmax,
                     rng=:panphasia, panphasia_descriptor=desc, format=:generic, filename="ic.hdf5",
                     use_2LPT=lpt2, transfer="eisenstein", sigma_8=sigma_8,
                     ref_extent=ref_extent, ref_center=ref_center, padding=padding)
    conf = joinpath(wd, "music.conf")
    MusicLib.write_config(spec, conf; filename=out, numthreads=16)
    if !isempty(extra) || transfer != "eisenstein" || !isempty(transfer_file)
        txt = read(conf, String)
        txt = replace(txt, r"transfer\s*=\s*eisenstein" => "transfer     = $transfer")
        for (k, v) in extra   # replace an existing key, else append (to the last section, [poisson])
            rx = Regex("^" * k * "\\s*=.*\$", "m")
            txt = occursin(rx, txt) ? replace(txt, rx => "$k = $v") : txt * "\n$k = $v\n"
        end
        if !isempty(transfer_file)   # [cosmology] key for the tabulated-transfer plugins
            txt = replace(txt, "[cosmology]\n" => "[cosmology]\ntransfer_file = $transfer_file\n")
        end
        write(conf, txt)
    end
    MusicLib.set_threads!(16)
    rc = MusicLib.music_generate_in(conf, wd)
    rc == 0 || error("MUSIC failed rc=$rc: " * MusicLib.last_error())
    return out
end

"""
Run MUSIC in a FRESH julia process (with a watchdog + retries): repeated in-process MUSIC/PANPHASIA runs
occasionally deadlock at "calculating PANPHASIA random numbers" (observed in ~2 of ~40 sequential runs).
"""
function run_music(name; force=false, kw...)
    out = joinpath(SCRATCH, name, "ic.hdf5")
    isfile(out) && !force && return out
    args = join(["$k=$(repr(v))" for (k, v) in kw], ", ")
    code = "include($(repr(@__FILE__))); _run_music_inproc($(repr(name)); force=true, $args)"
    for attempt in 1:3
        p = run(pipeline(`$(Base.julia_cmd()) --project=$(@__DIR__) -e $code`, stdout=devnull, stderr=devnull); wait=false)
        t0 = time()
        while process_running(p) && time() - t0 < 600; sleep(1); end
        if process_running(p); kill(p); wait(p); @warn "MUSIC run $name hung; retrying" attempt; continue; end
        isfile(out) && success(p) && return out
    end
    error("MUSIC run $name failed")
end

using FFTW, Statistics, Printf, LinearAlgebra
"Integer wavevector components (cycles per box) for an n-grid, FFT ordering."
kint(n) = [i <= n ÷ 2 ? i : i - n for i in 0:n-1]
"Full-FFT grids (kx,ky,kz) in units of 2π/L and |k|/k_f."
function kgrid(n)
    k = kint(n)
    return [sqrt(k[i]^2 + k[j]^2 + k[l]^2) for i in 1:n, j in 1:n, l in 1:n]
end
