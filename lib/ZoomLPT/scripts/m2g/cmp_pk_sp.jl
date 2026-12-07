# Step 4b gate: per-level band power ratio P_B/P_A and cross-correlation r(k) of x (the 3 components summed) of two dumps in the dense layout (B = block-sparse run),
# evaluated on the bounding box of the level's tier cells (+16 cells, clipped), cells outside the sparse set D masked to zero in BOTH runs, level-mean removed (inside the mask), Hann taper.
#   julia -t 16 --project=../p10 cmp_pk_sp.jl <noise dir> <xv A (dense)> <xv B (sparse)> <H> <lsp> [lo=19]
using HDF5, Printf, Statistics, Mmap, FFTW
using HDF5: attributes
include(joinpath(@__DIR__, "sp_geom.jl"))
FFTW.set_num_threads(16)
nd, xA, xB = ARGS[1:3]; H = parse(Int, ARGS[4]); lsp = parse(Int, ARGS[5]); lo = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 19
ICS = get(ENV, "M2G_ICYML", "/zpool/nvme/data/tabel_scratch/deepzoom/gas/maskic/l27/ics.h5"); B = 16
meta = read_m2g_meta(nd); lmax = maximum(keys(meta.lev)); d = test_layout(ICS, lmax)
off = Dict{Int,NTuple{3,Int}}(); for ln in eachline(joinpath(nd, "meta.txt")); t = split(ln); (!isempty(t) && t[1] == "L") && (v = parse.(Int, t[2:end]); off[v[1]] = Tuple(v[11:13])); end
geoG = Dict(L => (n=meta.lev[L].pn, off=off[L]) for L in keys(meta.lev))
cells = Dict(L => local_cells(meta, d, L) for L in lsp:lmax)
D = H > 0 ? mask_tiles(L -> cells[L], geoG, lsp, lmax, B, H) : Dict{Int,Set{NTuple{3,Int}}}()
hann(n) = [sin(π * (i - 0.5) / n)^2 for i in 1:n]
edges = [0.0, 0.03, 0.06, 0.12, 0.25, 0.5, 0.75, 1.01]
@printf("A=%s\nB=%s  H=%d lsp=%d\nlevel crop | band k/kNyq: %s\n", xA, xB, H, lsp, join([@sprintf("%.2f-%.2f", edges[i], edges[i+1]) for i in 1:length(edges)-1], "  "))
for l in lo:lmax
    pn = meta.lev[l].pn
    cl = local_cells(meta, d, l)
    lo_ = ntuple(a -> max(minimum(cl[a, :]) - 16, 0), 3); hi_ = ntuple(a -> min(maximum(cl[a, :]) + 16, pn[a] - 1), 3); cr = ntuple(a -> hi_[a] - lo_[a] + 1, 3)
    smooth(n) = (while true; m = n; for q in (2, 3, 5, 7); while m % q == 0; m ÷= q; end; end; m == 1 && return n; n -= 1; end)
    cr = ntuple(a -> smooth(cr[a]), 3)
    mask = trues(cr[3], cr[2], cr[1])
    if haskey(D, l)
        S = D[l]
        for i in 1:cr[1], j in 1:cr[2], k in 1:cr[3]; ((lo_[1] + i - 1) ÷ B, (lo_[2] + j - 1) ÷ B, (lo_[3] + k - 1) ÷ B) in S || (mask[k, j, i] = false); end
    end
    PA = zeros(length(edges) - 1); PB = copy(PA); PX = copy(PA)
    wz, wy, wx = hann(cr[3]), hann(cr[2]), hann(cr[1]); w = reshape(wz, :, 1, 1) .* reshape(wy, 1, :, 1) .* reshape(wx, 1, 1, :)
    for c in 0:2
        A = open(io -> Mmap.mmap(io, Array{Float32,3}, (pn[3] + 8, pn[2] + 8, pn[1] + 8)), joinpath(xA, @sprintf("x_%d_L%02d.f32", c, l)))
        Bm = open(io -> Mmap.mmap(io, Array{Float32,3}, (pn[3] + 8, pn[2] + 8, pn[1] + 8)), joinpath(xB, @sprintf("x_%d_L%02d.f32", c, l)))
        rng = (5+lo_[3]:4+lo_[3]+cr[3], 5+lo_[2]:4+lo_[2]+cr[2], 5+lo_[1]:4+lo_[1]+cr[1])
        a = Float32.(A[rng...]); b = Float32.(Bm[rng...])
        ma = sum(a[mask]) / count(mask); mb = sum(b[mask]) / count(mask)
        a .= ifelse.(mask, a .- ma, 0f0) .* w; b .= ifelse.(mask, b .- mb, 0f0) .* w
        fa = rfft(a); fb = rfft(b); nz, ny, nx = cr[3], cr[2], cr[1]
        for i in 1:size(fa, 3)
            kx = (i - 1 > nx ÷ 2 ? i - 1 - nx : i - 1) / (nx / 2)
            for j in 1:size(fa, 2)
                ky = (j - 1 > ny ÷ 2 ? j - 1 - ny : j - 1) / (ny / 2)
                for k in 1:size(fa, 1)
                    kz = (k - 1) / (nz / 2); kk = sqrt(kx^2 + ky^2 + kz^2); kk == 0 && continue
                    bi = 0; for q in 1:length(PA); edges[q] <= kk < edges[q+1] && (bi = q; break); end; bi == 0 && continue
                    u = fa[k, j, i]; v = fb[k, j, i]; PA[bi] += abs2(u); PB[bi] += abs2(v); PX[bi] += real(u * conj(v))
                end
            end
        end
    end
    @printf("L%2d %4dx%4dx%4d | ratio P_B/P_A: %s\n", l, cr..., join([@sprintf("%.4f", PB[i] / PA[i]) for i in eachindex(PA)], " "))
    @printf("%24s | r(k):            %s\n", "", join([@sprintf("%.5f", PX[i] / sqrt(PA[i] * PB[i])) for i in eachindex(PA)], " "))
    flush(stdout)
end
