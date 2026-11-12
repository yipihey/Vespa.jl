# Shared helpers of the P2 scripts (nested outside table).  Run with  julia -t 8 --project=lib/ZoomLPT/scripts  (MusicLib) or the gpu_gen project (CUDA).
using Printf, Statistics, LinearAlgebra
const P2DIR = "/zpool/nvme/data/tabel_scratch/deepzoom/p2"
const P2_BOX = 100.0
const P2_ZSTART = 50.0
const P2_DESC = "[Panph1,L9,(53,81,107),S1,CH-999,VESPA_P2_L100]"     # fresh descriptor (not the EAGLE one of T0)
const P2_NS = 0.9667
const P2_SIG8 = 0.8159
mkpath(P2DIR)

"""
Run ONE MUSIC2 job in a fresh julia process (watchdog 1800 s, 16 threads).  Check `pgrep -u tabel -fa 'MUSIC|music_capi'` by hand first.
`ref_center`/`ref_extent` in box fractions; `transfer_file` = camb_file table (T·W in cols 2,3,7,11,12).  Returns the HDF5 path; the config log is next to it.
"""
function p2_run_music(name; levelmin, levelmax=levelmin, lpt2=false, ref_center=(0.5, 0.5, 0.5), ref_extent=(0.2, 0.2, 0.2), padding=8,
                      transfer_file, sigma_8, desc=P2_DESC, box=P2_BOX, force=false)
    wd = joinpath(P2DIR, name); out = joinpath(wd, "ic.hdf5")
    isfile(out) && !force && return out
    mkpath(wd)
    code = """
    using MusicLib
    wd = $(repr(wd)); out = $(repr(out))
    spec = MusicSpec(boxlength=$(box), zstart=$(P2_ZSTART), levelmin=$(levelmin), levelmax=$(levelmax),
                     rng=:panphasia, panphasia_descriptor=$(repr(desc)), format=:generic, filename="ic.hdf5",
                     use_2LPT=$(lpt2), transfer="eisenstein", sigma_8=$(sigma_8),
                     ref_extent=$(repr(ref_extent)), ref_center=$(repr(ref_center)), padding=$(padding))
    conf = joinpath(wd, "music.conf")
    MusicLib.write_config(spec, conf; filename=out, numthreads=16)
    txt = read(conf, String)
    txt = replace(txt, r"transfer\\s*=\\s*eisenstein" => "transfer     = camb_file")
    txt = replace(txt, "[cosmology]\\n" => "[cosmology]\\ntransfer_file = $(transfer_file)\\n")
    write(conf, txt)
    MusicLib.set_threads!(16)
    rc = MusicLib.music_generate_in(conf, wd)
    rc == 0 || error("MUSIC failed rc=\$rc: " * MusicLib.last_error())
    """
    for attempt in 1:3
        p = run(pipeline(`$(Base.julia_cmd()) --project=$(joinpath(@__DIR__, "..")) -e $code`, stdout=joinpath(wd, "stdout.txt"), stderr=joinpath(wd, "stderr.txt")); wait=false)
        t0 = time()
        while process_running(p) && time() - t0 < 1800; sleep(2); end
        if process_running(p); kill(p); wait(p); @warn "MUSIC run $name hung; retrying" attempt; continue; end
        isfile(out) && success(p) && return out
    end
    error("MUSIC run $name failed (see $wd/stderr.txt)")
end

# ---- filtered transfer table ------------------------------------------------------------------------------
include(joinpath(@__DIR__, "..", "filtertable.jl"))
const T0_POWERSPEC = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpC/u6_1lpt/input_powerspec.txt"     # EH T from MUSIC itself (WP-C)

"Write T·W for the camb_file plugin; returns (table path, σ8 for the filtered run = σ8 sqrt(I_f/I_u))."
function p2_filter_table(kc; n=6, tag="kc")
    W(k) = supergauss(k, kc, n)
    ks0, T0 = read_music_T(T0_POWERSPEC; nspec=P2_NS)
    ksel = exp.(range(log(2e-4), log(2e2), step=0.015)); Tk = loglog_interp(ks0, T0, ksel)
    tab = joinpath(P2DIR, "tf_$(tag).txt")
    write_tf_table(tab, ksel, Tk; W)
    Iu = sigma8_integral(ksel, Tk, k -> 1.0; nspec=P2_NS); If = sigma8_integral(ksel, Tk, W; nspec=P2_NS)
    return tab, P2_SIG8 * sqrt(If / Iu)
end
