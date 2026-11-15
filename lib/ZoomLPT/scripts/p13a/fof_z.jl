# P13a: FoF (b=0.2, >=32) of a parent snapshot at z (default 30 and 25) -> OUT/fof_<parent>_z<z>.h5 with Np, Lagrangian centre q_c (all halos).
# Same operator as p10/targets10.jl (cells with >= 6 particles prefilter).  julia --project=../p10 -t16 fof_z.jl p10|t4 30 25
using HDF5, Printf, Statistics, Mmap, Dates
include("common.jl"); include(joinpath(@__DIR__, "..", "p10", "fof10.jl")); include(joinpath(@__DIR__, "..", "t4", "metrics.jl"))
parname = ARGS[1]; zs = parse.(Float64, ARGS[2:end]); par = PARENTS[parname]; N = par.N; L = par.L; n = N^3; H = L / N
function prefilter(pos, N, L, n)
    cs = L / N; cnt = zeros(UInt8, N^3)
    cellof(j) = (i = min(N - 1, floor(Int, pos[1, j] / cs)); jj = min(N - 1, floor(Int, pos[2, j] / cs)); k = min(N - 1, floor(Int, pos[3, j] / cs)); i + 1 + N * jj + N^2 * k)
    for j in 1:n; e = cellof(j); cnt[e] < 0xff && (cnt[e] += 0x01); end
    keep = Vector{Bool}(undef, n); Threads.@threads for j in 1:n; keep[j] = cnt[cellof(j)] >= 6; end
    return findall(keep)
end
for z in zs
    t0 = time()
    pos = if parname == "p10"; Mmap.mmap("/zpool/nvme/data/tabel_scratch/deepzoom/p10/parent/snap_z$(z).pos.f32", Matrix{Float32}, (3, n))
    else h5open(f -> read(f["pos"]), "/zpool/nvme/data/tabel_scratch/zoomlpt/wpL/parent/snap_z$(z).h5", "r"); end
    pos = reshape(pos, 3, n)
    sel = prefilter(pos, N, L, n); say(@sprintf("z=%g prefilter: %d of %d", z, length(sel), n))
    Xs = Matrix{Float32}(undef, 3, length(sel)); Threads.@threads for a in eachindex(sel); Xs[:, a] = pos[:, sel[a]]; end
    halos, _ = fof_halos(Xs, L, N; b = 0.2, minnp = 32)
    isempty(halos) && (say("no halos"); h5open(f -> (f["Np"] = Int[]; f["q_c"] = zeros(3, 0)), joinpath(OUT, "fof_$(parname)_z$(Int(z)).h5"), "w"); continue)
    halos = [sel[Int.(h)] for h in halos]; nps = length.(halos)
    lq(e) = (((e - 1) % N) + 0.5) * H, ((((e - 1) ÷ N) % N) + 0.5) * H, (((e - 1) ÷ N^2) + 0.5) * H
    qcs = zeros(3, length(halos))
    Threads.@threads for i in eachindex(halos)
        ids = halos[i]; ref = lq(ids[1]); s = zeros(3)
        for e in ids; q = lq(e); for k in 1:3; s[k] += minimg(q[k] - ref[k], L); end; end
        qcs[:, i] = mod.(collect(ref) .+ s ./ length(ids), L)
    end
    h5open(f -> (f["Np"] = nps; f["q_c"] = qcs), joinpath(OUT, "fof_$(parname)_z$(Int(z)).h5"), "w")
    say(@sprintf("z=%g: %d halos, largest %d (%.0f s)", z, length(halos), nps[1], time() - t0))
end
