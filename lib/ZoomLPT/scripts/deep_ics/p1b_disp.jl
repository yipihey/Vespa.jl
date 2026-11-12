# P1b item 2: MUSIC's FD/multigrid displacement on the finest patch vs a spectral psi1 computed from MUSIC's own delta.
#   julia --project=.. -t 8 p1b_disp.jl LMAX TF ACC [grad_order]
include(joinpath(@__DIR__, "deep_validate.jl"))
function read_lev(h5, lev, name; nb=4)
    h5open(h5) do f
        a = permutedims(read(f[@sprintf("level_%03d_DM_%s", lev, name)]), (3, 2, 1)); a[nb+1:end-nb, nb+1:end-nb, nb+1:end-nb]
    end
end
function main_disp(lmax, tf, acc; patch=96, nb=64, tag="")
    wd = "/zpool/nvme/data/tabel_scratch/deepzoom/p1/p1b/disp_L$(lmax)_acc$(acc)$tag"; mkpath(wd)
    write_conf(joinpath(wd, "a.conf"); lmin=7, lmax, box=BOX, desc=descriptor(UL, UORG, 1, "DEEPZOOM_U100"), tf, acc)
    t, rss = run_music(wd, "a.conf"); @printf("L%d acc=%s: %.1f s %.0f MB\n", lmax, acc, t, rss)
    h = joinpath(wd, "ic.hdf5")
    δ = read_lev(h, lmax, "rho"); n = size(δ, 1)
    hh = 1 / 2.0^lmax                                   # cell size in box units
    kk = [2π * (i <= n ÷ 2 + 1 ? i - 1 : i - 1 - n) / (n * hh) for i in 1:n]
    δhp = detrend(δ, 3)
    F = fft(δhp)
    for (ci, c) in enumerate(("dx", "dy", "dz"))
        ci == 2 && continue
        k2 = [kk[i]^2 + kk[j]^2 + kk[l]^2 for i in 1:n, j in 1:n, l in 1:n]; k2[1] = 1
        kc = ci == 1 ? reshape(kk, n, 1, 1) : reshape(kk, 1, 1, n)
        ψs = real(ifft(im .* kc .* F ./ k2))                # grad.d = -delta  =>  d_k = i k delta_k / k^2
        ψm = read_lev(h, lmax, c)
        o = (n - nb) ÷ 2; sl(x) = x[o+1:o+nb, o+1:o+nb, o+1:o+nb]
        println("--- $c: MUSIC FD displacement vs spectral(delta), central $(nb)^3, rms(MUSIC)=$(std(sl(ψm))) rms(spec)=$(std(sl(ψs)))")
        for deg in (6, 10), r in spectra_compare(sl(ψm), sl(ψs); deg)
            @printf("  poly%-2d k=[%2d,%2d) 1-C=%.3e  amp(spec/MUSIC)=%.4f\n", deg, r.kmin, r.kmax, r.omC, r.ampratio)
        end
    end
end
main_disp(parse(Int, ARGS[1]), ARGS[2], ARGS[3])
