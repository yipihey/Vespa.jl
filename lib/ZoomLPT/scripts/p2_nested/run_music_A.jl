# P2 validation 2 inputs: nested (levelmin 7 → levelmax 9) and unigrid (512³) 1LPT+2LPT MUSIC runs, filtered transfer.  ONE run at a time.
#   julia --project=lib/ZoomLPT/scripts lib/ZoomLPT/scripts/p2_nested/run_music_A.jl [nested|unigrid]
include(joinpath(@__DIR__, "common_p2.jl"))
which = isempty(ARGS) ? "nested" : ARGS[1]
kNyq7 = π * 2^7 / P2_BOX
kc = 0.5 * kNyq7
tab, sig = p2_filter_table(kc; tag="A_kc$(round(kc, digits=4))")
@printf("k_Nyq(7) = %.4f, k_c = %.4f, table %s, sigma_8(filtered) = %.8f\n", kNyq7, kc, tab, sig)
center = (0.37, 0.52, 0.44)
if which == "nested"
    for lpt2 in (false, true)
        t0 = time()
        out = p2_run_music(lpt2 ? "A_nest_2lpt" : "A_nest_1lpt"; levelmin=7, levelmax=9, lpt2, ref_center=center, ref_extent=(0.2, 0.2, 0.2),
                           transfer_file=tab, sigma_8=sig)
        @printf("%s done in %.1f s\n", out, time() - t0)
    end
else
    for lpt2 in (false, true)
        t0 = time()
        out = p2_run_music(lpt2 ? "A_uni_2lpt" : "A_uni_1lpt"; levelmin=9, levelmax=9, lpt2, transfer_file=tab, sigma_8=sig)
        @printf("%s done in %.1f s\n", out, time() - t0)
    end
end
