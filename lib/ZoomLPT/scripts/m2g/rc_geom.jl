# restrict-consistent geometry test: x of several GPU-port runs (different padding, same levels) vs a reference run (the LAST argument), composite-leaf fields.
#   Composite x: C_L = x_L with every cell covered by level L+1 replaced by the 8-mean of C_{L+1} (MUSIC cmode=fine), so a cell's value is what a leaf particle there would get.
#   Mask at level L = the cells of the FIRST run's box that are NOT covered by level L+1 in the first run (the smallest geometry's leaves; inside every other run's box).
#   Metric per level: rms(C_run - C_ref)/rms(C_ref) with the level-wise mean difference removed (frame constant), overall, by distance (own-box-face, cells of level L) bins, and by class (leaf | covered in that run).
#   julia -t 8 rc_geom.jl <lo> <hi> <name:dump:xv> ... <ref name:dump:xv>      (first run = mask run; last = reference)
using Printf, Mmap
include(joinpath(@__DIR__, "ar_common.jl"))
const BOTHLEAF = get(ENV, "RC_BOTHLEAF", "0") == "1"; const NB = 4; lo = parse(Int, ARGS[1]); hi = parse(Int, ARGS[2])
runs = [(s = split(a, ':'); (name = s[1], m = meta(s[2]), xv = s[3])) for a in ARGS[3:end]]
edges = [16, 32, 64, 10^6]
function composite(run, c)
    m = run.m; C = Dict{Int,Array{Float64,3}}()
    for l in hi:-1:lo
        n = m[l].p_n; A = open(io -> Mmap.mmap(io, Array{Float32,3}, (n[3] + 2NB, n[2] + 2NB, n[1] + 2NB)), joinpath(run.xv, @sprintf("x_%d_L%02d.f32", c, l)))
        X = Float64.(A[NB+1:NB+n[3], NB+1:NB+n[2], NB+1:NB+n[1]])
        if l < hi
            r = cov(m, l + 1); F = C[l+1]; nz, ny, nx = size(F) .÷ 2
            X[r...] .= [0.125 * (F[2k-1, 2j-1, 2i-1] + F[2k, 2j-1, 2i-1] + F[2k-1, 2j, 2i-1] + F[2k, 2j, 2i-1] + F[2k-1, 2j-1, 2i] + F[2k, 2j-1, 2i] + F[2k-1, 2j, 2i] + F[2k, 2j, 2i]) for k in 1:nz, j in 1:ny, i in 1:nx]
        end
        C[l] = X
    end
    return C
end
m0 = runs[1].m; ref = runs[end]; nb = length(edges)
# accumulators [level][run][bin or class]: n, sd, sdd, sa, saa
acc = Dict((l, r, k) => zeros(5) for l in lo:hi, r in 1:length(runs)-1, k in 1:(nb+3))      # bins 1..nb, then total (nb+1), class leaf (nb+2), class covered (nb+3)
for c in 0:2
    Cref = composite(ref, c); Cr = [composite(runs[r], c) for r in 1:length(runs)-1]
    for l in lo:hi
        n0 = m0[l].p_n; a0 = m0[l].p_abs; cov0 = l < hi ? cov(m0, l + 1) : nothing; covref = l < hi ? cov(ref.m, l + 1) : nothing; covr = Any[l < hi ? cov(runs[r].m, l + 1) : nothing for r in 1:length(runs)-1]
        for r in 1:length(runs)-1
            mr = runs[r].m[l]; off = a0 .- mr.p_abs; or = a0 .- ref.m[l].p_abs; nr = mr.p_n; X = Cr[r][l]; Y = Cref[l]; X0 = X
            T = Threads.maxthreadid(); loc = [zeros(5, nb + 3) for _ in 1:T]
            Threads.@threads for i in 1:n0[1]
                a = loc[Threads.threadid()]
                for j in 1:n0[2], k in 1:n0[3]
                    (cov0 !== nothing && k in cov0[1] && j in cov0[2] && i in cov0[3]) && continue
                    ir = (i + off[1], j + off[2], k + off[3]); iy = (i + or[1], j + or[2], k + or[3])
                    (BOTHLEAF && covref !== nothing && iy[3] in covref[1] && iy[2] in covref[2] && iy[1] in covref[3]) && continue
                    dist = min(ir[1] - 1, nr[1] - ir[1], ir[2] - 1, nr[2] - ir[2], ir[3] - 1, nr[3] - ir[3])
                    b = findfirst(e -> dist < e, edges)
                    iscov = covr[r] !== nothing && ir[3] in covr[r][1] && ir[2] in covr[r][2] && ir[1] in covr[r][3]
                    x = X[ir[3], ir[2], ir[1]]; y = Y[iy[3], iy[2], iy[1]]; d = x - y
                    for q in (b, nb + 1, iscov ? nb + 3 : nb + 2); a[1, q] += 1; a[2, q] += d; a[3, q] += d * d; a[4, q] += y; a[5, q] += y * y; end
                end
            end
            for q in 1:nb+3; acc[(l, r, q)] .+= sum(a[:, q] for a in loc); end
        end
    end
end
for l in lo:hi
    println("L$l  (mask cells: ", Int(acc[(l, 1, nb + 1)][1] ÷ 3), ")   rel rms of C_run - C_ref (level-mean removed) / spread of C_ref;  columns: all | dist<16 | <32 | <64 | >=64 (cells of own box face) | class leaf | class covered(in run)")
    for r in 1:length(runs)-1
        tot = acc[(l, r, nb + 1)]; md = tot[2] / tot[1]; ma = tot[4] / tot[1]
        f(q) = (a = acc[(l, r, q)]; a[1] == 0 ? "      -  " : @sprintf("%.2e", sqrt(max(a[3] - 2md * a[2] + a[1] * md^2, 0) / max(a[5] - 2ma * a[4] + a[1] * ma^2, 1e-300))))
        println(@sprintf("  %-10s ", runs[r].name), join([f(q) for q in (nb + 1, 1, 2, 3, 4, nb + 2, nb + 3)], "  "))
    end
end
