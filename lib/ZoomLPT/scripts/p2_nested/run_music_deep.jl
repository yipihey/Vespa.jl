# P2 validation 3 inputs: deep nested run (levelmin 7 → levelmax LMAX, small refinement region), 1LPT + 2LPT, same universe/filter as case A.
#   julia --project=lib/ZoomLPT/scripts lib/ZoomLPT/scripts/p2_nested/run_music_deep.jl LMAX
include(joinpath(@__DIR__, "common_p2.jl"))
lmax = parse(Int, ARGS[1])
kc = 0.5 * π * 2^7 / P2_BOX
tab, sig = p2_filter_table(kc; tag="A_kc$(round(kc, digits=4))")
ext = 128 / 2^lmax            # finest patch = 128 cells (box fraction)
center = (0.37, 0.52, 0.44)
for lpt2 in (false, true)
    t0 = time()
    out = p2_run_music(lpt2 ? "D$(lmax)_2lpt" : "D$(lmax)_1lpt"; levelmin=7, levelmax=lmax, lpt2, ref_center=center, ref_extent=(ext, ext, ext),
                       transfer_file=tab, sigma_8=sig)
    @printf("%s done in %.1f s\n", out, time() - t0)
end
