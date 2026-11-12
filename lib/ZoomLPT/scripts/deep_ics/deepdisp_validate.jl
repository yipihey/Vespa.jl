# P1c validation of DeepDisp. Needs MUSIC runs from deep_validate.jl / deep_p1b.jl (dirs given as ARGS).
#   julia --project=.. -t 8 deepdisp_validate.jl MODE ...
#   MODE = music  RUNDIR_1LPT [RUNDIR_2LPT]  -- finest-level psi1 (psi2) vs MUSIC's displacement (levels where MUSIC is reliable)
#   MODE = cube   LMAX                       -- finest-level psi1/psi2 vs the independent periodic sub-cube (b) (P1b layout p1/p1b/L<lmax>/{a1,b1})
#   MODE = scale  RUNDIR                     -- per-level rms of psi', padding/order/taper sweep
include(joinpath(@__DIR__, "deep_validate.jl")); include(joinpath(@__DIR__, "..", "..", "src", "deepdisp.jl")); using .DeepDisp; FFTW.set_num_threads(1)  # FFTW.jl spawn_apply segfaults intermittently with threaded plans (see memory: FFTW threading crash); LinearAlgebra.BLAS.set_num_threads(8)
function rdd(h5, lev, name; nb=4)
    h5open(h5) do f
        a = permutedims(read(f[@sprintf("level_%03d_DM_%s", lev, name)]), (3, 2, 1)); a[nb+1:end-nb, nb+1:end-nb, nb+1:end-nb]
    end
end
function load(dir)
    lg = parse_log(dir); lv = read_deep(joinpath(dir, "ic.hdf5"), lg.shift, 7)
    f = lv[end]; xs = Int64.(f.start) .+ f.n .÷ 2
    return lv, xs
end
cubeoffs(lv, nb=64, j=4) = (f = lv[end]; q = 2^j; o = Int[]; for d in 1:3
    c = [x for x in 0:(f.n[d]-nb) if mod(f.start[d] + x, q) == 0 && (d > 1 || isodd(div(f.start[d] + x, q)))]; push!(o, c[cld(length(c), 2)]) end; o)
shells(a, b; deg=10) = spectra_compare(a, b; deg)
function printsh(tag, rows); for r in rows; @printf("  %-22s k=[%2d,%2d) 1-C=%.3e amp(b/a)=%.4f\n", tag, r.kmin, r.kmax, r.omC, r.ampratio); end; end

mode = ARGS[1]; 
if mode == "music"
    dir = ARGS[2]; lv, xs = load(dir); lmax = lv[end].l
    t = @elapsed res = solve_deep(lv, BOX, xs)
    @printf("DeepDisp solve: %d levels, %.1f s\n", length(lv), t)
    f = res[end]; n = f.n; c = Tuple(Int(xs[d] - f.start[d]) + 1 for d in 1:3)
    o = (n[1] - 64) ÷ 2; sl(x) = x[o+1:o+64, o+1:o+64, o+1:o+64]
    for (ci, cn) in ((1, "dx"), (3, "dz"))
        mu = rdd(joinpath(dir, "ic.hdf5"), lmax, cn) .* BOX; mu = mu .- mu[c...]
        mine = f.ψ[:, :, :, ci]
        d = sl(mine) .- sl(mu)
        @printf("level %d %s: rms mine=%.4e MUSIC=%.4e  rms(diff)/rms = %.3e  (after deg-10 polynomial removal: %.3e)\n", lmax, cn, std(sl(mine)), std(sl(mu)),
                sqrt(mean(d .^ 2)) / std(sl(mu)), std(detrend(sl(mine), 10) .- detrend(sl(mu), 10)) / std(detrend(sl(mu), 10)))
        printsh("mine vs MUSIC $cn", shells(sl(mu), sl(mine)))
    end
    if length(ARGS) >= 3   # 2LPT run: psi2 = d2 - d1 (box units * L), sign/units of T0
        dir2 = ARGS[3]
        for (ci, cn) in ((1, "dx"),)
            d1 = rdd(joinpath(dir, "ic.hdf5"), lmax, cn) .* BOX; d2 = rdd(joinpath(dir2, "ic.hdf5"), lmax, cn) .* BOX
            mu = d2 .- d1; mu = mu .- mu[c...]; mine = f.ψ2[:, :, :, ci]
            @printf("level %d psi2 %s: rms mine=%.4e MUSIC(2LPT-1LPT)=%.4e rms(diff)/rms=%.3e\n", lmax, cn, std(sl(mine)), std(sl(mu)), sqrt(mean((sl(mine) .- sl(mu)) .^ 2)) / std(sl(mu)))
            printsh("mine vs MUSIC psi2", shells(sl(mu), sl(mine)))
        end
    end
elseif mode == "cube"
    lmax = parse(Int, ARGS[2]); wd = "/zpool/nvme/data/tabel_scratch/deepzoom/p1/p1b/L$lmax"
    lv, xs = load(joinpath(wd, "a1")); nb = 64
    t = @elapsed res = solve_deep(lv, BOX, xs)
    @printf("L%d DeepDisp solve: %.1f s for %d levels\n", lmax, t, length(lv))
    println("per-level frame-relative rms: level, cell[Mpc/h], rms(psi')[Mpc/h], rms(psi')/cell, rms(psi2')/cell, |V| (uniform part, Float64)")
    for r in res[1:max(1, (lmax - 8) ÷ 8):end]; local hh = BOX / 2.0^r.l; @printf("  L%2d  %.3e  %.3e  %.3e  %.3e  %.3e\n", r.l, hh, std(r.ψ), std(r.ψ) / hh, std(r.ψ2) / hh, norm(r.V)); end
    r = res[end]; local hh = BOX / 2.0^r.l; @printf("  L%2d  %.3e  %.3e  %.3e  %.3e  %.3e\n", r.l, hh, std(r.ψ), std(r.ψ) / hh, std(r.ψ2) / hh, norm(r.V))
    f = res[end]; offs = cubeoffs(lv); sl(x) = x[offs[1]+1:offs[1]+nb, offs[2]+1:offs[2]+nb, offs[3]+1:offs[3]+nb]
    boxb = BOX * nb / 2.0^lmax
    # (b): MUSIC unigrid psi1 (FFT-accurate in a periodic box) and spectral psi2 of the sub-cube delta
    db = rdd(joinpath(wd, "b1", "ic.hdf5"), 6, "rho")
    _, _, ψ2b, _ = DeepDisp.solve_periodic(db, boxb)
    for (ci, cn) in ((1, "dx"), (3, "dz"))
        ψb = rdd(joinpath(wd, "b1", "ic.hdf5"), 6, cn) .* boxb
        println("--- L$lmax $cn psi1: solver (finest patch) vs MUSIC unigrid sub-cube (b);  rms mine=$(std(sl(f.ψ[:, :, :, ci])))  (b)=$(std(ψb))")
        printsh("psi1 solver vs (b)", shells(sl(f.ψ[:, :, :, ci]), ψb))
    end
    println("--- L$lmax psi2 x: solver vs spectral psi2 of the sub-cube delta (short-short part expected to agree; long-mode tides differ)")
    printsh("psi2 solver vs (b)", shells(sl(f.ψ2[:, :, :, 1]), ψ2b[:, :, :, 1]))
    # tidal prediction: psi2_pred = psi2(b) + (3/14) iso^-1 [ 2 (dbar*delta_b - Tbar_ij T_b,ij) ]  with Tbar = mean tide of the solver over the cube
    Tb_ = DeepDisp.poisson_all(db, boxb / 64; pad=0)[2]
    Tbar = [mean(sl(f.T[:, :, :, q])) for q in 1:6]; wts = [1, 1, 1, 2, 2, 2]
    Scross = 2 .* (sum(Tbar[1:3]) .* db .- sum(wts[q] * Tbar[q] .* Tb_[:, :, :, q] for q in 1:6))
    ψ2x = DeepDisp.poisson_all(Scross, boxb / 64; pad=0, want=:psi, scale=3 / 14)[1]
    ψ2pred = ψ2b .+ ψ2x
    @printf("  cube-mean tide of the solver (T11..T23): %s ; rms psi2: solver %.3e (b) %.3e pred %.3e ; rms of cross-term part %.3e\n", round.(Tbar, sigdigits=3), std(sl(f.ψ2[:, :, :, 1])), std(ψ2b[:, :, :, 1]), std(ψ2pred[:, :, :, 1]), std(ψ2x[:, :, :, 1]))
    printsh("psi2 solver vs pred(b+tide)", shells(sl(f.ψ2[:, :, :, 1]), ψ2pred[:, :, :, 1]))
    # tidal tensor too
    Tb = DeepDisp.poisson_all(db, boxb / 64; pad=0)[2]
    printsh("T11 solver vs (b)", shells(sl(f.T[:, :, :, 1]), Tb[:, :, :, 1]))
elseif mode == "scale"
    dir = ARGS[2]; lv, xs = load(dir)
    res = solve_deep(lv, BOX, xs; verbose=true)
    println("level  cell[Mpc/h]  rms(psi')[Mpc/h]  rms(psi')/cell  rms(psi2')  |V|")
    for r in res; h = BOX / 2.0^r.l; @printf("  %2d  %.3e  %.3e  %.3e  %.3e  %.3e\n", r.l, h, std(r.ψ), std(r.ψ) / h, std(r.ψ2), norm(r.V)); end
end
