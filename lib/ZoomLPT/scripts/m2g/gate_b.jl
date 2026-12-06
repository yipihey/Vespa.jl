# P6b gate B (offline): x, v per level from the streamed L27 run (raw Float32 padded dumps) vs MUSIC2 gpuref dump.   julia gate_b.jl <ref dump> <our dir>
using Printf, Statistics
refdir, ours = ARGS[1], ARGS[2]; NB = 4
noisedir = get(ENV, "M2G_NOISEDIR", "/zpool/nvme/data/tabel_scratch/music_gpu_port/l27/noise26/dump")
lev = Dict{Int,Any}()
for l in readlines(joinpath(noisedir, "meta.txt"))
    t = split(l); (length(t) > 0 && t[1] == "L") || continue
    v = parse.(Int, t[2:end]); lev[v[1]] = Tuple(v[17:19])      # Poisson n (x,y,z)
end
worst = Dict("x" => 0.0, "v" => 0.0)
for L in sort(collect(keys(lev))), c in 0:2, nm in ("x", "v")
    n = lev[L]; nz, ny, nx = n[3], n[2], n[1]
    ref = Array{Float64,3}(undef, nz, ny, nx); open(io -> read!(io, ref), joinpath(refdir, @sprintf("%s_%d_L%02d.f64", nm, c, L)))
    A = Array{Float32,3}(undef, nz + 2NB, ny + 2NB, nx + 2NB); open(io -> read!(io, A), joinpath(ours, @sprintf("%s_%d_L%02d.f32", nm, c, L)))
    num = zeros(nx); den = zeros(nx)
    Threads.@threads for i in 1:nx
        a = 0.0; d = 0.0
        @inbounds for j in 1:ny, k in 1:nz
            x = Float64(A[k+NB, j+NB, i+NB]); y = ref[k, j, i]; a += (x - y)^2; d += y^2
        end
        num[i] = a; den[i] = d
    end
    r = sqrt(sum(num) / sum(den)); worst[nm] = max(worst[nm], r)
    @printf("%s%d L%02d n=%s rel_rms %.3e\n", nm, c, L, string(n), r)
end
cyc = let s1 = 0, s2 = 0, cur = 0
    for l in eachline(joinpath(refdir, "log.txt"))
        startswith(l, "S solve 1LPT") && (cur = 1); startswith(l, "S solve 2LPT") && (cur = 2)
        startswith(l, "M cycle_err") && (cur == 1 ? (s1 += 1) : (s2 += 1))
    end
    (s1, s2)
end
println("MUSIC cycles (1LPT, 2LPT) = ", cyc)
ok = worst["x"] <= 1e-5 && worst["v"] <= 1e-5
println(ok ? "GATE B (x,v) PASS" : "GATE B (x,v) FAIL", "  worst x ", worst["x"], "  v ", worst["v"])
println("===== EXIT $(ok ? 0 : 1) =====")
