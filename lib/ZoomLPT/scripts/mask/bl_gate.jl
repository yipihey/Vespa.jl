# R7 gate: block-local ICs (P17_BLOCKLOCAL=1) vs the dense ICs of the same prep: particle set identity, displacement / momentum differences per level (rms, quantiles in cells), rigid per-level offsets.
#   julia --project=../p10 bl_gate.jl <run_dense.toml> <run_bl.toml> [out.txt]
using ZoomLPT, TOML, Statistics, Printf
const ZL = ZoomLPT; cA = TOML.parsefile(ARGS[1]); cB = TOML.parsefile(ARGS[2]); out = length(ARGS) >= 3 ? open(ARGS[3], "w") : devnull
lg(args...) = (s = string(args...); println(s); println(out, s); flush(out))
A = ZL.read_deep_zoom_ics(cA["ics"]); B = ZL.read_deep_zoom_ics(cB["ics"]); L = 16384.0
size(A.q) == size(B.q) || error("particle counts differ: $(size(A.q, 2)) vs $(size(B.q, 2))"); A.level == B.level || error("level arrays differ"); maximum(abs.(A.q .- B.q)) == 0 || lg("WARNING: lattice positions differ (max ", maximum(abs.(A.q .- B.q)), ")")
lg("particles ", size(A.q, 2), " ; V identical: ", A.V == B.V)
dA = A.xrel .- A.q; dB = B.xrel .- B.q; qs = (0.5, 0.9, 0.99, 0.999)
for l in sort(unique(A.level))
    id = findall(==(l), A.level); dx = L / 2.0^l; d = dB[:, id] .- dA[:, id]; r = sqrt(mean(abs2, d)) / sqrt(mean(abs2, dA[:, id])); off = vec(mean(d; dims=2))
    a = sort(vec(sqrt.(sum(abs2, d; dims=1)))) ./ dx; qd = [a[clamp(ceil(Int, q * length(a)), 1, length(a))] for q in qs]
    p = B.prel[:, id] .- A.prel[:, id]; rp = sqrt(mean(abs2, p)) / sqrt(mean(abs2, A.prel[:, id])); ap = sort(vec(sqrt.(sum(abs2, p; dims=1)))); qp = [ap[clamp(ceil(Int, q * length(ap)), 1, length(ap))] / sqrt(mean(abs2, A.prel[:, id])) for q in qs]
    lg(@sprintf("level %2d: %9d particles | dx: rms diff/rms %.2e, rigid offset (%.1e %.1e %.1e) Mpc/h = %.2f cells, |dx| quantiles 50/90/99/99.9 %% in cells: %s | p: rms diff/rms %.2e, quantiles/rms %s", l, length(id), r, off..., sqrt(sum(abs2, off)) / dx,
                join([@sprintf("%.1e", x) for x in qd], " "), rp, join([@sprintf("%.1e", x) for x in qp], " ")))
end
