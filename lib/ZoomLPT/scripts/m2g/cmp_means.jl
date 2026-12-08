# V-weighted particle means of the species potentials (the bulk) of two psi dirs and the derived v_bc, d_b: julia cmp_means.jl <noise dir> <psi A (ref)> <psi B>   env M2G_ICYML
using HDF5, Printf, Statistics
include(joinpath(@__DIR__, "sp_geom.jl"))
nd, pA, pB = ARGS[1:3]; ICS = get(ENV, "M2G_ICYML", "/zpool/nvme/data/tabel_scratch/deepzoom/gas/maskic/l27/ics.h5")
meta = read_m2g_meta(nd); lmax = maximum(keys(meta.lev)); d = test_layout(ICS, lmax); cf = 299792.458 / 0.67742
function means(dir)
    out = Dict{String,Vector{Float64}}()
    for nm in ("dc", "db", "Gc", "Gb")
        s = zeros(3); w = 0.0
        for l in d.levs
            st = true_start(meta, l); pn = meta.lev[l].pn; nl = 2^l; r = findfirst(==(l), d.lev):findlast(==(l), d.lev); V = (meta.L / nl)^3
            for c in 0:2
                A = open_level(joinpath(dir, @sprintf("%s_%d_L%02d", nm, c, l)), pn; NB=4); acc = zeros(length(r))
                Threads.@threads for q in eachindex(r); e = r[q]; i = mod(d.tt[1, e] - st[1], nl); j = mod(d.tt[2, e] - st[2], nl); k = mod(d.tt[3, e] - st[3], nl); acc[q] = lvget(A, i, j, k; NB=4); end
                s[c+1] += V * sum(acc); c == 0 && (w += V * length(r))
            end
        end
        out[nm] = s ./ w .* meta.L
    end
    out
end
mA = means(pA); mB = means(pB)
for (nm, f) in (("v_bc", m -> cf .* (m["Gb"] .- m["Gc"])), ("d_b", m -> m["db"] .- m["dc"]))
    a = f(mA); b = f(mB); @printf("%s ref %s new %s  rel diff |d|/|ref| %.3e\n", nm, string(round.(a, sigdigits=7)), string(round.(b, sigdigits=7)), sqrt(sum(abs2, a .- b) / sum(abs2, a)))
end
for nm in ("dc", "db", "Gc", "Gb"); @printf("<%s> rel diff %.3e\n", nm, sqrt(sum(abs2, mA[nm] .- mB[nm]) / sum(abs2, mA[nm]))); end
