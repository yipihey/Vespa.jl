# compare two two-fluid checkpoints: per-origin bit equality of every hierarchy field + raw particles + counters
using Serialization
a = deserialize(ARGS[1]); b = deserialize(ARGS[2]); ok = true
chk(name, c) = (global ok &= c; println(rpad(name, 34), c ? "IDENTICAL" : "DIFFERENT"))
chk("nlevels", length(a.levels) == length(b.levels))
for l in 1:min(length(a.levels), length(b.levels))
    A = a.levels[l]; B = b.levels[l]; ia = Dict(o => i for (i, o) in enumerate(A.origins)); ib = Dict(o => i for (i, o) in enumerate(B.origins))
    chk("L$(l-1) block set ($(length(ia)) vs $(length(ib)))", keys(ia) == keys(ib))
    keys(ia) == keys(ib) || continue
    for f in (:D, :S1, :S2, :S3, :Tau, :Ge, :phi)
        fa = getfield(A, f); fb = getfield(B, f); eq = all(fa[:, ia[o]] == fb[:, ib[o]] for o in keys(ia)); chk("L$(l-1).$f", eq)
        if !eq; mx = maximum(maximum(abs.(Float64.(fa[:, ia[o]]) .- Float64.(fb[:, ib[o]]))) for o in keys(ia)); println("   max |diff| = ", mx); end
    end
    chk("L$(l-1).species", all(A.sp[t][:, ia[o]] == B.sp[t][:, ib[o]] for o in keys(ia), t in eachindex(A.sp)))
end
ea = a.extra; eb = b.extra
chk("step/a", ea.step == eb.step && ea.a == eb.a)
for k in keys(ea.rs.parts); eq = ea.rs.parts[k] == eb.rs.parts[k]; chk("particles.$k", eq); eq || println("   max |diff| = ", maximum(abs.(Float64.(ea.rs.parts[k]) .- Float64.(eb.rs.parts[k])))); end
chk("counters+outside", ea.rs.hz_nstep == eb.rs.hz_nstep && ea.rs.gs_nstep == eb.rs.gs_nstep && ea.rs.outside == eb.rs.outside)
println(ok ? "RESULT: resume == continuous (bit-identical)" : "RESULT: DIFFERENCES")
