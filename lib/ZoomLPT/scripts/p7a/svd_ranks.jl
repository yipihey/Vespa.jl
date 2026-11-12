include(joinpath(@__DIR__, "load.jl"))
zstart = parse(Float64, get(ENV, "ZSTART", "1000"))
bg, lt = load_lin(; zstart)
a0 = 1 / (1 + zstart)
bands = [(1e-3, 1e4), (1e-3, 1e-1), (1e-1, 10.0), (10.0, 1e3), (1e3, 1e4), (1e4, 1e7)]
println("# zstart=$zstart; ranks needed for max rel err (weighted ALS, floor 0.02 rms) <= (1e-3, 1e-4); err list = errors for rank 1..")
for sp in (:c, :b, :m), (zend, lab) in ((30.0, "z->30"), (0.0, "z->0"))
    ar = (a0, 1 / (1 + zend))
    kb = sp === :c ? bands : bands[1:5]
    t = svd_rank_table(lt, sp; kbands=kb, aranges=[ar], rmax=8)
    for r in t
        @printf("%s %-5s k=[%g,%g]  rank(1e-3)=%s rank(1e-4)=%s   err(r=1..)= %s\n", sp, lab, r.kband[1], r.kband[2], r.ranks[1] == 0 ? ">8" : r.ranks[1], r.ranks[2] == 0 ? ">8" : r.ranks[2],
                join([@sprintf("%.1e", e) for e in r.errs], " "))
    end
end
