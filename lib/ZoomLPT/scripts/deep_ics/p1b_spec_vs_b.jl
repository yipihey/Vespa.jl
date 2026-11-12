# psi1 from spectral(delta of the deep nested patch) vs MUSIC's unigrid periodic sub-cube displacement (b).
# Reuses p1b/L<lmax>/{a1,b1} written by deep_p1b.jl.   julia --project=.. -t 8 p1b_spec_vs_b.jl LMAX
include(joinpath(@__DIR__, "deep_validate.jl"))
function read_lev(h5, lev, name; nb=4)
    h5open(h5) do f
        a = permutedims(read(f[@sprintf("level_%03d_DM_%s", lev, name)]), (3, 2, 1)); a[nb+1:end-nb, nb+1:end-nb, nb+1:end-nb]
    end
end
lmax = parse(Int, ARGS[1]); nb = 64; j = 4; q = 2^j
wd = "/zpool/nvme/data/tabel_scratch/deepzoom/p1/p1b/L$lmax"
lg = parse_log(joinpath(wd, "a1")); tr, ln, _ = true_start(joinpath(wd, "a1", "ic.hdf5"), lg.shift, 7)
offs = Int[]
for d in 1:3
    cands = [o for o in 0:(ln[d]-nb) if mod(tr[d] + o, q) == 0 && (d > 1 || isodd(div(tr[d] + o, q)))]
    push!(offs, cands[cld(length(cands), 2)])
end
δ = read_lev(joinpath(wd, "a1", "ic.hdf5"), lmax, "rho"); n = size(δ, 1); hh = 1 / 2.0^lmax
kk = [2π * (i <= n ÷ 2 + 1 ? i - 1 : i - 1 - n) / (n * hh) for i in 1:n]
F = fft(detrend(δ, 3)); k2 = [kk[i]^2 + kk[j]^2 + kk[l]^2 for i in 1:n, j in 1:n, l in 1:n]; k2[1] = 1
boxb = BOX * nb / 2.0^lmax
sl(x) = x[offs[1]+1:offs[1]+nb, offs[2]+1:offs[2]+nb, offs[3]+1:offs[3]+nb]
for (ci, c) in ((1, "dx"), (3, "dz"))
    kc = ci == 1 ? reshape(kk, n, 1, 1) : reshape(kk, 1, 1, n)
    ψs = sl(real(ifft(im .* kc .* F ./ k2))) .* BOX
    ψb = read_lev(joinpath(wd, "b1", "ic.hdf5"), 6, c) .* boxb
    ψm = sl(read_lev(joinpath(wd, "a1", "ic.hdf5"), lmax, c)) .* BOX
    println("--- L$lmax $c: rms spec(a)=$(std(ψs)) MUSIC(a)=$(std(ψm)) (b)=$(std(ψb)) Mpc/h")
    for deg in (10,), (nm, X) in (("spectral(delta_a)", ψs), ("MUSIC FD(a)", ψm)), r in spectra_compare(X, ψb; deg)
        @printf("  %-18s k=[%2d,%2d) 1-C=%.3e amp(b/x)=%.4f\n", nm, r.kmin, r.kmax, r.omC, r.ampratio)
    end
end
