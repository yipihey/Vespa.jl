# snoop_cpu.jl — B1: inference snooping of the BlockAMR CPU fixture (the PrecompileTools workload's case).
#   julia --project=<env with SnoopCompile> tools/snoop_cpu.jl [nsteps=3]
# Prints (a) the inference time split of building the fixture and of `nsteps` hybrid steps, (b) the top inference-time offenders (by exclusive time),
# (c) the number of MethodInstances inferred, (d) invalidations caused by loading BlockAMR on top of the stable stack.
using SnoopCompileCore
invs = @snoop_invalidations using BlockAMR
using SnoopCompile, Printf
const BA = BlockAMR
Base.include(BA, joinpath(dirname(pathof(BA)), "precompile_fixture.jl"))      # defines BA._pcw_hz (no PrecompileTools needed)
nsteps = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 3
local hz
tinf1 = @snoop_inference (hz = BA._pcw_hz(:cpu))
tinf2 = @snoop_inference (a = 0.02; for _ in 1:nsteps; a *= 1.02; BA.hybrid_step!(hz, a); end)
for (nm, t) in (("fixture build (HybridZoom setup, tiers, streamed store)", tinf1), ("hybrid steps", tinf2))
    println("== ", nm, ": inference time ", @sprintf("%.2f s", SnoopCompile.inclusive(t)), ", ", length(SnoopCompile.flatten(t)) - 1, " MethodInstances")
    ft = SnoopCompile.flatten(t)
    for r in sort(ft; by = exclusive, rev = true)[1:min(12, end)]
        @printf("   %6.3f s  %s\n", exclusive(r), first(string(r.mi_info.mi), 150))
    end
end
tr = invalidation_trees(invs)
println("== invalidations from loading BlockAMR: ", length(tr), " trees, ", sum(length(SnoopCompile.uinvalidated(invs)); init = 0), " unique MethodInstances")
