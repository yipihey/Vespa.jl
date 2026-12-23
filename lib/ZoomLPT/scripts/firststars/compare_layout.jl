# Compare the particle layout of two runs: julia compare_layout.jl <dir A> <dir B>      (level, qidx, lattice attributes, tiers, mask, run.toml numbers)
using HDF5, TOML
A, B = ARGS; bad = String[]
chk(name, ok) = (println(rpad(name, 28), ok ? "identical" : "DIFFERENT"); ok || push!(bad, name))
h5open(joinpath(A, "ics.h5")) do a; h5open(joinpath(B, "ics.h5")) do b
    for k in ("n", "levels", "level_count", "level_dx", "level_V", "q_ref", "q_ref_level", "q_ref_idx2", "boxlength", "a_start", "R_T", "R_N"); chk("ics " * k, read(attributes(a)[k]) == read(attributes(b)[k])); end
    chk("ics level_fc", read(a["level_fc"]) == read(b["level_fc"])); n = length(a["level"])
    if n == length(b["level"])
        ol = oq = true
        for c in 1:1<<25:n; r = c:min(c + (1 << 25) - 1, n); ol &= a["level"][r] == b["level"][r]; oq &= a["qidx"][:, r] == b["qidx"][:, r]; end
        chk("ics level (all)", ol); chk("ics qidx (all)", oq)
    end
end; end
h5open(joinpath(A, "ics_tiers.h5")) do a; h5open(joinpath(B, "ics_tiers.h5")) do b
    walk(g, p="") = reduce(vcat, [g[k] isa HDF5.Group ? walk(g[k], p * k * "/") : [p * k] for k in keys(g)]; init=String[])
    for k in walk(a); chk("tiers " * k, haskey(b, k) && read(a[k]) == read(b[k])); end
end; end
ra, rb = TOML.parsefile.(joinpath.((A, B), "run.toml"))
for k in sort!(collect(keys(ra))); k in ("name", "table", "ics", "tiers") && continue; chk("run.toml " * k, get(rb, k, nothing) == ra[k]); end
println(isempty(bad) ? "LAYOUT IDENTICAL" : "LAYOUT DIFFERS: " * join(bad, ", ")); exit(isempty(bad) ? 0 : 1)
