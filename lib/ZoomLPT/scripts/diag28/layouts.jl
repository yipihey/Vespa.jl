# valid level-26/28 layouts per (levelmin, n_tiers):  julia --project=lib/ZoomLPT/scripts/p10 layouts.jl
using ZoomLPT, Printf
const ZL = ZoomLPT
for (lev, lmin, J) in [(26,9,6),(26,10,5),(26,10,6),(26,10,7),(26,10,8),(26,9,7),(26,9,8),(28,10,8),(28,10,9),(27,9,7)]
    try
        l = ZL.ic_layout(lev; n_tiers=J, levelmin=lmin)
        @printf("L%d lmin %d J %d: lmax %d h_top %.5f NB %d pad %d n_total %d\n", lev, lmin, J, l.lmax, l.h_top, l.NB, l.pad, l.N_part)
    catch e
        println("L$lev lmin $lmin J $J: ", first(sprint(showerror, e), 120))
    end
end
