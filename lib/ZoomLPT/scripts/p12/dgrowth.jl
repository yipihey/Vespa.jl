# D(z)/D(a_start) of the run's growth law (rank-2 ODE law, effective D at k_ref = 1e6) -> dgrowth.csv.   julia --project=../p10 dgrowth.jl <run1 dir>
using ZoomLPT, TOML, Printf
const ZL = ZoomLPT
wd = ARGS[1]; cfg = TOML.parsefile(joinpath(wd, "run.toml")); tab = ZL.read_table(cfg["table"]); LT = ZL.LawTime(tab.growth)
a0 = cfg["a_start"]; D0 = ZL.lt_D(LT, a0)
open(joinpath(wd, "dgrowth.csv"), "w") do io
    println(io, "z,D_over_Dstart")
    for z in vcat(1000.0:-100:200.0, 190.0:-10:100.0, 98.0:-2:28.0, 27.0:-1:20.0); @printf(io, "%.1f,%.8e\n", z, ZL.lt_D(LT, 1 / (1 + z)) / D0); end
end
println("D(z=28)/D0 = ", ZL.lt_D(LT, 1 / 29) / D0)
