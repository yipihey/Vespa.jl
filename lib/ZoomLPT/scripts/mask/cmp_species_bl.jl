# gate: block-local species file vs the dense species file of the same target: per-level per-field rms(diff)/rms over the common finite stored cells, the CDM corrections of the particles,
# the frame quantities.   julia -t 16 --project=../p10 cmp_species_bl.jl <species_bl.jls> <species_dense.jls> <run_bl.toml> <run_dense.toml> [out.txt]
using ZoomLPT, Serialization, TOML, Statistics, Printf; const SPc = ZoomLPT.Species
A = deserialize(ARGS[1]); B = deserialize(ARGS[2]); cA = TOML.parsefile(ARGS[3]); cB = TOML.parsefile(ARGS[4]); out = length(ARGS) >= 5 ? open(ARGS[5], "w") : devnull
lg(args...) = (s = string(args...); println(s); println(out, s); flush(out))
function pairs_rms(a, b)
    s2 = 0.0; sd = 0.0; n = 0
    if a isa SPc.BlockArr && b isa SPc.BlockArr
        a.sz == b.sz || return (NaN, 0)
        for (x, y) in zip(a.grid, b.grid); (x === nothing || y === nothing) && continue
            for i in eachindex(x, y); (isfinite(x[i]) && isfinite(y[i])) || continue; s2 += Float64(y[i])^2; sd += (Float64(x[i]) - Float64(y[i]))^2; n += 1; end; end
    elseif !(a isa SPc.BlockArr) && !(b isa SPc.BlockArr)
        size(a) == size(b) || return (NaN, 0)
        for i in eachindex(a, b); (isfinite(a[i]) && isfinite(b[i])) || continue; s2 += Float64(b[i])^2; sd += (Float64(a[i]) - Float64(b[i]))^2; n += 1; end
    else; return (NaN, 0); end
    (sqrt(sd / max(s2, 1e-300)), n)
end
lg("levels BL ", A.lamr0, "..", A.lmax, " dense ", B.lamr0, "..", B.lmax, " ; particles ", A.npart, " / ", B.npart)
for l in sort(collect(intersect(keys(A.levels), keys(B.levels))))
    a = A.levels[l]; b = B.levels[l]; row = String[]
    (a.first == b.first && a.n == b.n) || lg("  level $l: GEOMETRY DIFFERS ", a.first, a.n, " vs ", b.first, b.n)
    for f in (:rb, :sb, :vb, :rm, :sm, :vm)
        x = getfield(a, f); y = getfield(b, f); (x === nothing || y === nothing) && continue
        r, n = pairs_rms(x, y); push!(row, @sprintf("%s %.2e (%d)", f, r, n))
    end
    lg(@sprintf("level %2d: rms diff/rms: %s", l, join(row, " | ")))
end
rd(x, y) = sqrt(mean(abs2, x .- y)) / sqrt(mean(abs2, y))
using ZoomLPT: read_deep_zoom_ics
iA = read_deep_zoom_ics(cA["ics"]); iB = read_deep_zoom_ics(cB["ics"])
cxA = A.xrel_new .- iA.xrel; cxB = B.xrel_new .- iB.xrel; cpA = A.prel_new .- iA.prel; cpB = B.prel_new .- iB.prel
lg(@sprintf("CDM correction: x: rms(corr_bl - corr_dense)/rms(corr_dense) %.3e (rms corr %.3e) ; p: %.3e (rms %.3e)", rd(cxA, cxB), sqrt(mean(abs2, cxB)), rd(cpA, cpB), sqrt(mean(abs2, cpB))))
lg("vbc BL ", A.vbc, " dense ", B.vbc, " ; db_shift BL ", A.db_shift, " dense ", B.db_shift, " ; vcm BL ", A.vcm, " dense ", B.vcm)
