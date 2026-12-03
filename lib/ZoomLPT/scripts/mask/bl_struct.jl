# Spatial structure of the block-local vs dense displacement difference at one level.  usage: julia -t 8 --project=../p10 bl_struct.jl <run_dense.toml> <run_bl.toml> <level> [B=64]
using ZoomLPT, TOML, Statistics, Printf
const ZL = ZoomLPT; cA = TOML.parsefile(ARGS[1]); cB = TOML.parsefile(ARGS[2]); lev = parse(Int, ARGS[3]); Bk = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 64
A = ZL.read_deep_zoom_ics(cA["ics"]); B = ZL.read_deep_zoom_ics(cB["ics"]); L = 16384.0; dx = L / 2.0^lev
id = findall(==(lev), A.level); q = A.q[:, id]; dA = (A.xrel .- A.q)[:, id]; dB = (B.xrel .- B.q)[:, id]; d = dB .- dA
rms(x) = sqrt(mean(abs2, x)); @printf("level %d: %d particles; rms dA %.3e, rms diff %.3e (rel %.2e)\n", lev, length(id), rms(dA), rms(d), rms(d) / rms(dA))
alpha = sum(d .* dA) / sum(dA .* dA); @printf("amplitude error: d = alpha*dA with alpha = %+.3e; residual after removing it: rel %.2e\n", alpha, rms(d .- alpha .* dA) / rms(dA))
off = vec(mean(d; dims=2)); @printf("mean offset/rms dA: %s\n", join([@sprintf("%.1e", o / rms(dA)) for o in off], " "))
# lattice cell index of the particle at its level, position inside the Bk-block
cell = floor.(Int, q ./ dx); inb = mod.(cell, Bk); fd = min.(inb, Bk - 1 .- inb); fdist = vec(minimum(fd; dims=1))
println("rms(diff)/rms(dA) by distance to the nearest block face (cells of this level):")
for (lo, hi) in ((0, 3), (4, 7), (8, 15), (16, 31)); m = (fdist .>= lo) .& (fdist .<= hi); any(m) && @printf("  %2d-%2d: %9d particles, rel %.2e\n", lo, hi, count(m), rms(d[:, m]) / rms(dA)); end
# large vs small scale: block-mean (over each Bk^3 block) of the difference vs the remainder
key = [(cell[1, i] ÷ Bk, cell[2, i] ÷ Bk, cell[3, i] ÷ Bk) for i in 1:size(cell, 2)]; groups = Dict{NTuple{3,Int},Vector{Int}}(); for (i, k) in enumerate(key); push!(get!(groups, k, Int[]), i); end
dm = similar(d); for (k, v) in groups; dm[:, v] .= mean(d[:, v]; dims=2); end
@printf("block-mean part of the difference: rel %.2e ; small-scale remainder: rel %.2e ; blocks: %d\n", rms(dm) / rms(dA), rms(d .- dm) / rms(dA), length(groups))
# dependence on the dense displacement magnitude (is the error in the large-displacement cells?)
ma = vec(sqrt.(sum(abs2, dA; dims=1))); qs = quantile(ma, [0.5, 0.9]); for (nm, m) in (("|dA| < median", ma .< qs[1]), ("median-90%", (ma .>= qs[1]) .& (ma .< qs[2])), (">90%", ma .>= qs[2])); @printf("  %-14s rel diff (to its own rms dA) %.2e\n", nm, rms(d[:, m]) / rms(dA[:, m])); end
# radial dependence: |q - q_ref| quantile bins (is the error in the outer part of the level's shell?)
qr = A.q[:, id]; qq = vec(sqrt.(sum(abs2, qr .- mean(qr; dims=2); dims=1))); edges = quantile(qq, [0, 0.2, 0.4, 0.6, 0.8, 1.0]); println("rel diff vs radius (quintiles of |q - mean q|):")
for i in 1:5; m = (qq .>= edges[i]) .& (qq .<= edges[i+1]); @printf("  r %.3f-%.3f: rel diff %.2e  (rms dA %.2e, abs diff rms %.2e)\n", edges[i], edges[i+1], rms(d[:, m]) / rms(dA[:, m]), rms(dA[:, m]), rms(d[:, m])); end
