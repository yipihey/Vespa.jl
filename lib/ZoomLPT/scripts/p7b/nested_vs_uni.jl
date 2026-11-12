# Post-process of nested_targets.jl: the unigrid reference is evaluated by TRILINEAR interpolation of the cell-centred 512^3 v_bc field averaged over the same ball sampled on the level-12
# lattice (the nearest-cell ball average of nested_targets.jl is resolution-limited: R = 0.2 Mpc/h contains ~1 unigrid cell of 0.25 Mpc/h).
#   julia --project=lib/ZoomLPT/scripts nested_vs_uni.jl <tsv> [R=0.2] [dx_sample=0.03125]
using HDF5, Printf, LinearAlgebra, Statistics
tsv = ARGS[1]; R = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 0.2; ds = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 0.03125
z = match(r"z(\d+)", basename(tsv))[1]
vu = h5open(f -> ntuple(i -> read(f["v" * "xyz"[i]]), 3), "/zpool/nvme/data/tabel_scratch/deepzoom/p7b/uni/vbc_uni9_z$(z).h5"); nu = size(vu[1], 1); dx = 128 / nu
function tri(q)
    f = ntuple(d -> q[d] / dx - 0.5, 3); i0 = ntuple(d -> floor(Int, f[d]), 3); t = ntuple(d -> f[d] - i0[d], 3)
    s = zeros(3)
    for c in 0:7
        a, b, e = c & 1, (c >> 1) & 1, (c >> 2) & 1
        w = (a == 1 ? t[1] : 1 - t[1]) * (b == 1 ? t[2] : 1 - t[2]) * (e == 1 ? t[3] : 1 - t[3])
        ii, jj, kk = mod(i0[1] + a, nu) + 1, mod(i0[2] + b, nu) + 1, mod(i0[3] + e, nu) + 1
        for d in 1:3; s[d] += w * vu[d][ii, jj, kk]; end
    end
    s
end
function ballavg(q)
    m = ceil(Int, R / ds); s = zeros(3); n = 0
    for k in -m:m, j in -m:m, i in -m:m
        (i^2 + j^2 + k^2) * ds^2 <= R^2 || continue
        s .+= tri(q .+ ds .* [i, j, k]); n += 1
    end
    s ./ n
end
rows = [parse.(Float64, split(l)) for l in eachline(tsv) if !startswith(l, "#") && !isempty(strip(l))]
dv = Float64[]; vm = Float64[]; ang = Float64[]
@printf("%3s %28s %26s %26s %7s %7s\n", "id", "q_true [Mpc/h]", "v_bc nested", "v_bc unigrid(trilinear)", "|dv|", "|v|")
for r in rows
    q = r[2:4]; vn = r[5:7]; vr = ballavg(q); d = norm(vn .- vr)
    push!(dv, d); push!(vm, norm(vr)); push!(ang, acosd(clamp(dot(vn, vr) / (norm(vn) * norm(vr)), -1, 1)))
    @printf("%3d (%7.3f %7.3f %7.3f) (%6.2f %6.2f %6.2f) (%6.2f %6.2f %6.2f) %7.3f %7.2f\n", r[1], q..., vn..., vr..., d, norm(vr))
end
@printf("rms |dv| = %.3f km/s ; max |dv| = %.3f ; mean |v_bc| = %.2f ; rms|dv|/rms|v| = %.4f ; max angle (|v|>10) = %.2f deg\n", sqrt(mean(abs2, dv)), maximum(dv), mean(vm), sqrt(mean(abs2, dv)) / sqrt(mean(abs2, vm)), maximum(ang[vm .> 10]))
