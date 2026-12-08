# Compare the per-level species potentials psi_s (dc, db, Gc, Gb; dumps <s>_<c>_Lxx.{f32,tiles}) of two runs at the leaf particle cells of the test layout (as cmp_sp.jl for x, v).
#   julia -t 16 --project=../p10 cmp_psi.jl <noise dir> <psi dir A (reference)> <psi dir B> [names=dc,db,Gc,Gb]     env M2G_ICYML = the ics.h5 layout
using HDF5, Printf, Statistics
include(joinpath(@__DIR__, "sp_geom.jl"))
nd, pA, pB = ARGS[1:3]; names = length(ARGS) >= 4 ? split(ARGS[4], ",") : ["dc", "db", "Gc", "Gb"]
ICS = get(ENV, "M2G_ICYML", "/zpool/nvme/data/tabel_scratch/deepzoom/gas/maskic/l27/ics.h5")
meta = read_m2g_meta(nd); lmax = maximum(keys(meta.lev)); d = test_layout(ICS, lmax)
function gather_nm(dir, nm)
    X = zeros(3, d.N); ranges = Dict(l => findfirst(==(l), d.lev):findlast(==(l), d.lev) for l in d.levs)
    for c in 0:2
        for l in sort(d.levs; rev=true)
            st = true_start(meta, l); pn = meta.lev[l].pn; nl = 2^l; r = ranges[l]
            A = open_level(joinpath(dir, @sprintf("%s_%d_L%02d", nm, c, l)), pn; NB=4)
            Threads.@threads for e in r
                i = mod(d.tt[1, e] - st[1], nl); j = mod(d.tt[2, e] - st[2], nl); k = mod(d.tt[3, e] - st[3], nl)
                @inbounds X[c+1, e] = lvget(A, i, j, k; NB=4)
            end
        end
    end
    return X
end
function st(a, b, idx)
    da = a[:, idx]; db = b[:, idx]; df = da .- db
    sp = sum(abs2, da .- mean(da; dims=2)); mr = sqrt(sum(abs2, df .- mean(df; dims=2)))
    return sqrt(sum(abs2, df) / sum(abs2, da)), mr / sqrt(sum(abs2, da)), mr / sqrt(sp)
end
w = 0.0
for nm in names
    A = gather_nm(pA, nm); B = gather_nm(pB, nm); @printf("== %s: lev N | raw/rms mean-removed/rms mean-removed/spread\n", nm)
    for l in sort(unique(d.lev))
        idx = findall(==(l), d.lev); s = st(A, B, idx); global w = max(w, s[2]); @printf("L%-4d %9d | %.3e %.3e %.3e\n", l, length(idx), s...)
    end
end
@printf("worst mean-removed / rms %.3e\n", w)
