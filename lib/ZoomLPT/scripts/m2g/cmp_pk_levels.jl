# Step 4a: per-level band power ratio P_B/P_A and cross-correlation r of the GPU-port x (xv dumps x_c_Lxx.f32, NB = 4 ghosts) of two runs on the SAME geometry (same noise-dir meta).
#   julia -t 16 --project=../p10 cmp_pk_levels.jl <meta dir> <xv dir A> <xv dir B> [mrg=16] [lo=9] [hi=27]
# Poisson box cropped by mrg cells per edge (and to a 2,3,5,7-smooth size), level mean removed, Hann taper, rfft; x components summed.  Bands in k / k_Nyq(level).
using Printf, Statistics, Mmap, FFTW
include(joinpath(@__DIR__, "ics_common.jl"))
FFTW.set_num_threads(16)
meta, xA, xB = ARGS[1], ARGS[2], ARGS[3]; mrg = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 16; lo = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 9; hi = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 27
M = read_m2g_meta(meta)
smooth(n) = (while true; m = n; for p in (2, 3, 5, 7); while m % p == 0; m ÷= p; end; end; m == 1 && return n; n -= 1; end)
hann(n) = [sin(π * (i - 0.5) / n)^2 for i in 1:n]
edges = [0.0, 0.03, 0.06, 0.12, 0.25, 0.5, 0.75, 1.01]
@printf("meta=%s\nA=%s\nB=%s (mrg %d)\nlevel  crop | band k/kNyq: %s\n", meta, xA, xB, mrg, join([@sprintf("%.2f-%.2f", edges[i], edges[i+1]) for i in 1:length(edges)-1], "  "))
for l in lo:hi
    haskey(M.lev, l) || continue
    pn = M.lev[l].pn; m = l == M.lmin ? 0 : mrg
    cr = ntuple(a -> smooth(pn[a] - 2m), 3)         # (x, y, z) sizes; arrays are (z, y, x) = (pn[3], pn[2], pn[1]) + 8
    o = ntuple(a -> m + (pn[a] - 2m - cr[a]) ÷ 2, 3)
    PA = zeros(length(edges) - 1); PB = copy(PA); PX = copy(PA); cnt = zeros(Int, length(edges) - 1)
    wz, wy, wx = hann(cr[3]), hann(cr[2]), hann(cr[1])
    for c in 0:2
        A = open(io -> Mmap.mmap(io, Array{Float32,3}, (pn[3] + 8, pn[2] + 8, pn[1] + 8)), joinpath(xA, @sprintf("x_%d_L%02d.f32", c, l)))
        B = open(io -> Mmap.mmap(io, Array{Float32,3}, (pn[3] + 8, pn[2] + 8, pn[1] + 8)), joinpath(xB, @sprintf("x_%d_L%02d.f32", c, l)))
        rng = (5+o[3]:4+o[3]+cr[3], 5+o[2]:4+o[2]+cr[2], 5+o[1]:4+o[1]+cr[1])
        a = Float32.(A[rng...]); b = Float32.(B[rng...]); a .-= mean(a); b .-= mean(b)
        a .*= reshape(wz, :, 1, 1) .* reshape(wy, 1, :, 1) .* reshape(wx, 1, 1, :); b .*= reshape(wz, :, 1, 1) .* reshape(wy, 1, :, 1) .* reshape(wx, 1, 1, :)
        fa = rfft(a); fb = rfft(b); a = nothing; b = nothing
        nz, ny, nx = cr[3], cr[2], cr[1]
        nt = Threads.maxthreadid(); tA = zeros(nt, length(PA)); tB = copy(tA); tX = copy(tA); tc = zeros(Int, nt, length(PA)); ed = collect(edges)
        Threads.@threads :static for i in 1:size(fa, 3)
            t = Threads.threadid()
            kx = (i - 1 > nx ÷ 2 ? i - 1 - nx : i - 1) / (nx / 2)
            for j in 1:size(fa, 2)
                ky = (j - 1 > ny ÷ 2 ? j - 1 - ny : j - 1) / (ny / 2)
                for k in 1:size(fa, 1)
                    kz = (k - 1) / (nz / 2); kk = sqrt(kx^2 + ky^2 + kz^2); kk == 0 && continue
                    bi = 0; for q in 1:length(PA); ed[q] <= kk < ed[q+1] && (bi = q; break); end; bi == 0 && continue
                    u = fa[k, j, i]; v = fb[k, j, i]
                    tA[t, bi] += abs2(u); tB[t, bi] += abs2(v); tX[t, bi] += real(u * conj(v))
                end
            end
        end
        PA .+= vec(sum(tA; dims=1)); PB .+= vec(sum(tB; dims=1)); PX .+= vec(sum(tX; dims=1))
    end
    @printf("L%2d %4dx%4dx%4d | ratio P_B/P_A: %s\n", l, cr..., join([@sprintf("%.4f", PB[i] / PA[i]) for i in eachindex(PA)], " "))
    @printf("%24s | r(k):            %s\n", "", join([@sprintf("%.4f", PX[i] / sqrt(PA[i] * PB[i])) for i in eachindex(PA)], " "))
    flush(stdout)
end
