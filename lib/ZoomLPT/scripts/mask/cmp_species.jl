# ic-l29: compare the baryon fields of two species files (different resolution / patch centre, same phases) on a common Lagrangian grid of level LV over the mask bounding box.
#   julia --project=../p10 cmp_species.jl <species A.jls> <species B.jls> <mask cells.h5> <level>      (A = coarser reference, e.g. L26; B = L28)
using ZoomLPT, Serialization, HDF5, FFTW, Statistics, Printf; const SP = ZoomLPT.Species
A = deserialize(ARGS[1]); B = deserialize(ARGS[2]); LV = parse(Int, ARGS[4]); L = 16384.0; dx = L / 2.0^LV
cells = h5open(h -> Int.(read(h["cells"])), ARGS[3]); dm = L / 2.0^24; lo = vec(minimum(cells; dims=2)); hi = vec(maximum(cells; dims=2))
a = A.levels[LV]; b = B.levels[LV]
# absolute position of the first cell centre of each crop: q_ref + first (rel. offsets), h^-1 Mpc
fa = A.q_ref .+ collect(a.first); fb = B.q_ref .+ collect(b.first)
# common grid: cell centres of level LV (global index lattice) covering the mask bbox (+ 4 level-24 cells)
sh = ntuple(c -> round(Int, -A.db_shift[c] / dx), 3)       # the baryon pattern is stored at q = x - d_b: the grid follows the shifted mask
i0 = ntuple(c -> floor(Int, (lo[c] - 4) * dm / dx) + sh[c], 3); i1 = ntuple(c -> ceil(Int, (hi[c] + 5) * dm / dx) + sh[c], 3); n = i1 .- i0 .+ 1
get_(f, fr, lev, key, c) = (arr = getfield(lev, key); idx = ntuple(k -> round(Int, (( (i0[k] + c[k] - 1 + 0.5) * dx) - fr[k]) / lev.dx) + 1, 3); (all(1 .<= idx .<= size(arr)[1:3]) ? (arr isa SP.BlockArr || ndims(arr) == 3 ? arr[idx...] : NaN) : NaN))
function field(f, fr, lev, key)
    out = fill(NaN32, n...)
    Threads.@threads for k in 1:n[3]; for j in 1:n[2], i in 1:n[1]
        out[i, j, k] = Float32(get_(f, fr, lev, key, (i, j, k)))
    end; end
    return out
end
dxs = abs(a.dx / dx - 1) < 1e-9 && abs(b.dx / dx - 1) < 1e-9 || error("level spacing mismatch")
# the cell-centre lattices of the two files coincide on the global grid (same level): offsets differ only by q_ref (an integer number of cells)
fa_off = maximum(abs.((fa .- ((i0 .- 1) .+ 0.5) .* dx) ./ dx .- round.((fa .- ((i0 .- 1) .+ 0.5) .* dx) ./ dx)))
@printf("level %d, common grid %s cells (%.1f x %.1f x %.1f kpc/h); lattice offset between the two files (fraction of a cell): %.2e\n", LV, string(n), 1e3 * n[1] * dx, 1e3 * n[2] * dx, 1e3 * n[3] * dx, fa_off)
for key in (:rb, :sb1, :vb1)
    kk = key == :sb1 ? :sb : key == :vb1 ? :vb : key
    if key == :rb
        x = field(A, fa, a, :rb); y = field(B, fb, b, :rb)
    else
        # first component of the 4-D fields
        fx(lev, fr, f) = (arr = getfield(lev, kk); out = fill(NaN32, n...); Threads.@threads for k in 1:n[3]; for j in 1:n[2], i in 1:n[1]
            idx = ntuple(q -> round(Int, (((i0[q] + (q == 1 ? i : q == 2 ? j : k) - 1 + 0.5) * dx) - fr[q]) / lev.dx) + 1, 3)
            all(1 .<= idx .<= size(arr)[1:3]) && (out[i, j, k] = Float32(arr[idx..., 1])); end; end; out)
        x = fx(a, fa, A); y = fx(b, fb, B)
    end
    ok = isfinite.(x) .& isfinite.(y); nok = count(ok)
    nok == 0 && (println(key, ": no common finite cells"); continue)
    xs = x[ok]; ys = y[ok]
    @printf("%-4s common finite cells %d (%.0f %% of the grid): rms A %.4e B %.4e (ratio %.4f) ; mean A %.3e B %.3e ; corr %.6f ; max|A-B| %.3e (%.2e of rms A)\n", String(key), nok, 100nok / prod(n), sqrt(mean(abs2, xs)), sqrt(mean(abs2, ys)), sqrt(mean(abs2, ys)) / sqrt(mean(abs2, xs)), mean(xs), mean(ys), cor(xs, ys), maximum(abs.(xs .- ys)), maximum(abs.(xs .- ys)) / sqrt(mean(abs2, xs)))
    if key == :rb
        # P(k) and cross-correlation over the whole common box with the weight  ok(cell) x Hann  (zero outside the stored blocks): the same window for both fields
        hw(m) = [sin(π * (i - 0.5) / m)^2 for i in 1:m]; W = Float64.(ok) .* hw(n[1]) .* reshape(hw(n[2]), 1, :) .* reshape(hw(n[3]), 1, 1, :)
        X = Float64.(replace(x, NaN32 => 0f0)) .* W; Y = Float64.(replace(y, NaN32 => 0f0)) .* W; fa_ = rfft(X); fb_ = rfft(Y)
        kf = 2π / (maximum(n) * dx); fxi(i, m) = i - 1 > m ÷ 2 ? i - 1 - m : i - 1; nb = 8; ed = exp.(range(log(3kf), log(0.8 * π / dx); length=nb + 1)); pa = zeros(nb); pb = zeros(nb); pc = zeros(nb)
        for k3 in 1:n[3], k2 in 1:n[2], k1 in 1:size(fa_, 1)
            kk = 2π / dx * sqrt((fxi(k1, n[1]) / n[1])^2 + (fxi(k2, n[2]) / n[2])^2 + (fxi(k3, n[3]) / n[3])^2); (kk >= ed[1] && kk < ed[end]) || continue
            j = clamp(searchsortedlast(ed, kk), 1, nb); pa[j] += abs2(fa_[k1, k2, k3]); pb[j] += abs2(fb_[k1, k2, k3]); pc[j] += real(fa_[k1, k2, k3] * conj(fb_[k1, k2, k3]))
        end
        println("  P(k) of rb over the stored cells (window = stored-cell mask x Hann): k[h/Mpc]  P_B/P_A  r(k)")
        for j in 1:nb; @printf("   %9.3e  %.4f  %.5f\n", sqrt(ed[j] * ed[j+1]), pb[j] / pa[j], pc[j] / sqrt(pa[j] * pb[j])); end
    end
end
