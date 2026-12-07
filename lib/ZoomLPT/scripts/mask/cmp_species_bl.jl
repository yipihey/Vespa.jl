# gate: block-local species file vs the dense species file of the same target: per-level per-field rms(diff)/rms over the common finite stored cells, the CDM corrections of the particles,
# the frame quantities.   julia -t 16 --project=../p10 cmp_species_bl.jl <species_bl.jls> <species_dense.jls> <run_bl.toml> <run_dense.toml> [out.txt]
using ZoomLPT, Serialization, TOML, Statistics, Printf; const SPc = ZoomLPT.Species
A = deserialize(ARGS[1]); B = deserialize(ARGS[2]); cA = TOML.parsefile(ARGS[3]); cB = TOML.parsefile(ARGS[4]); out = length(ARGS) >= 5 ? open(ARGS[5], "w") : devnull
lg(args...) = (s = string(args...); println(s); println(out, s); flush(out))
# geometry-aware: crops may differ in extent (ours is clipped to the minimal covering box); the cells are matched through the lattice offset o = round((first_a - first_b)/dx) (index in b = index in a + o);
# a cell contributes if both are finite; `masked` = cells inside the common box with a non-finite value in either (crop-edge NaN layers of rb, unstored blocks); `nonoverlap` = cells of a outside b's box
function pairs_rms(a, b, fa, fb, dx)
    o = ntuple(c -> round(Int, (fa[c] - fb[c]) / dx), 3); na = size(a); nb = size(b); cs = ndims(a) == 4 ? (1:size(a, 4)) : (0,)
    s2 = zeros(Threads.maxthreadid()); sd = zeros(Threads.maxthreadid()); n = zeros(Int, Threads.maxthreadid()); nm = zeros(Int, Threads.maxthreadid()); no = zeros(Int, Threads.maxthreadid())
    Threads.@threads for k in 1:na[3]
        t = Threads.threadid(); kb = k + o[3]
        for j in 1:na[2], i in 1:na[1]
            ib = i + o[1]; jb = j + o[2]
            if !(1 <= ib <= nb[1] && 1 <= jb <= nb[2] && 1 <= kb <= nb[3]); no[t] += 1; continue; end
            for c in cs
                x = c === 0 ? a[i, j, k] : a[i, j, k, c]; y = c === 0 ? b[ib, jb, kb] : b[ib, jb, kb, c]
                (isfinite(x) && isfinite(y)) || (nm[t] += 1; continue)
                s2[t] += Float64(y)^2; sd[t] += (Float64(x) - Float64(y))^2; n[t] += 1
            end
        end
    end
    (sqrt(sum(sd) / max(sum(s2), 1e-300)), sum(n), sum(nm), sum(no))
end
lg("levels BL ", A.lamr0, "..", A.lmax, " dense ", B.lamr0, "..", B.lmax, " ; particles ", A.npart, " / ", B.npart)
for l in sort(collect(intersect(keys(A.levels), keys(B.levels))))
    a = A.levels[l]; b = B.levels[l]; row = String[]
    (a.first == b.first && a.n == b.n) || lg("  level $l: geometry differs (compared on the common box): ", a.n, " vs ", b.n)
    for f in (:rb, :sb, :vb, :rm, :sm, :vm)
        x = getfield(a, f); y = getfield(b, f); (x === nothing || y === nothing) && continue
        r, n, nm, no = pairs_rms(x, y, a.first, b.first, a.dx); push!(row, @sprintf("%s %.2e (n %d, masked %d, outside ref box %d)", f, r, n, nm, no))
    end
    lg(@sprintf("level %2d: rms diff/rms: %s", l, join(row, " | ")))
end
rd(x, y) = sqrt(mean(abs2, x .- y)) / sqrt(mean(abs2, y))
using ZoomLPT: read_deep_zoom_ics
iA = read_deep_zoom_ics(cA["ics"]); iB = read_deep_zoom_ics(cB["ics"])
cxA = A.xrel_new .- iA.xrel; cxB = B.xrel_new .- iB.xrel; cpA = A.prel_new .- iA.prel; cpB = B.prel_new .- iB.prel
lg(@sprintf("CDM correction: x: rms(corr_bl - corr_dense)/rms(corr_dense) %.3e (rms corr %.3e) ; p: %.3e (rms %.3e)", rd(cxA, cxB), sqrt(mean(abs2, cxB)), rd(cpA, cpB), sqrt(mean(abs2, cpB))))
lg("vbc BL ", A.vbc, " dense ", B.vbc, " ; db_shift BL ", A.db_shift, " dense ", B.db_shift, " ; vcm BL ", A.vcm, " dense ", B.vcm)
