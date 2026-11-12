# P1b: (1) 2LPT at depth, (2) spectral-vs-FD displacement at depth.
#   julia --project=.. -t 8 deep_p1b.jl LMAX TFFILE        (nb=64 cube in 96^3 finest patch, j=4, as deep_validate.jl)
include(joinpath(@__DIR__, "deep_validate.jl"))
const DSTART = 0.0126151   # D+_start printed by MUSIC (zstart=100)

function read_lev(h5, lev, name; nb=4)
    h5open(h5) do f
        a = permutedims(read(f[@sprintf("level_%03d_DM_%s", lev, name)]), (3, 2, 1))
        a[nb+1:end-nb, nb+1:end-nb, nb+1:end-nb]
    end
end

function cube_setup(lmax, ln, tr; nb=64, j=4)
    q = 2^j; offs = Int[]
    for d in 1:3
        cands = [o for o in 0:(ln[d]-nb) if mod(tr[d] + o, q) == 0 && (d > 1 || isodd(div(tr[d] + o, q)))]
        push!(offs, cands[cld(length(cands), 2)])
    end
    sb = tr .+ offs
    org = Tuple(div.(Int64.(UORG) .* Int64(2)^lmax .+ sb, q))
    return offs, descriptor(UL + lmax - j, org, nb ÷ q, "DEEPZOOM_SUB$lmax")
end

function p1b(lmax, tf; nb=64, j=4, outdir="/zpool/nvme/data/tabel_scratch/deepzoom/p1/p1b")
    wd = joinpath(outdir, "L$lmax"); udesc = descriptor(UL, UORG, 1, "DEEPZOOM_U100")
    lb = round(Int, log2(nb)); boxb = BOX * nb / 2.0^lmax
    res = Dict(); info = nothing
    for lpt in (false, true)
        tag = lpt ? "2" : "1"
        da = joinpath(wd, "a$tag"); mkpath(da)
        write_conf(joinpath(da, "a.conf"); lmin=7, lmax, box=BOX, desc=udesc, tf, lpt2=lpt)
        ta, ra = run_music(da, "a.conf"); lg = parse_log(da)
        tr, ln, _ = true_start(joinpath(da, "ic.hdf5"), lg.shift, 7)
        offs, bdesc = cube_setup(lmax, ln, tr; nb, j)
        db = joinpath(wd, "b$tag"); mkpath(db)
        write_conf(joinpath(db, "b.conf"); lmin=lb, lmax=lb, box=boxb, desc=bdesc, tf, lpt2=lpt)
        tb, rb = run_music(db, "b.conf")
        @printf("L%d lpt2=%s: (a) %.1f s %.0f MB   (b) %.1f s %.0f MB\n", lmax, lpt, ta, ra, tb, rb)
        sl(x) = x[offs[1]+1:offs[1]+nb, offs[2]+1:offs[2]+nb, offs[3]+1:offs[3]+nb]
        for c in ("dx", "dy", "dz")
            res[(tag, c, :a)] = sl(read_lev(joinpath(da, "ic.hdf5"), lmax, c)) .* BOX      # Mpc/h
            res[(tag, c, :b)] = read_lev(joinpath(db, "ic.hdf5"), lb, c) .* boxb
        end
        # stability: rms of displacement on every level of (a)
        if lpt
            rms = h5open(joinpath(da, "ic.hdf5")) do f
                [(l, std(read_lev(joinpath(da, "ic.hdf5"), l, "dx"))) for l in 7:lmax]
            end
            @printf("  (a,2LPT) rms(dx) [box units] per level, every 4th: %s\n", join([@sprintf("%d:%.2e", l, r) for (l, r) in rms[1:4:end]], " "))
            println("  per level: rms(d2-d1)/rms(d1), rms(delta), ratio/rms(delta)   [expect ~3/7=0.43 times O(1)]")
            for l in 8:max(1,(lmax-8)÷6):lmax
                d1 = [read_lev(joinpath(wd, "a1", "ic.hdf5"), l, c) for c in ("dx", "dy", "dz")]
                d2 = [read_lev(joinpath(wd, "a2", "ic.hdf5"), l, c) for c in ("dx", "dy", "dz")]
                rr = sqrt(sum(mean((d2[i] .- d1[i]) .^ 2) for i in 1:3) / sum(mean(d1[i] .^ 2) for i in 1:3))
                sd = std(read_lev(joinpath(wd, "a1", "ic.hdf5"), l, "rho"))
                @printf("    level %2d: %.3e  %.3e  %.3f\n", l, rr, sd, rr / sd)
            end
            @printf("  max/min over levels (finite? %s): %.3e / %.3e\n", all(isfinite ∘ last, rms), maximum(last.(rms)), minimum(last.(rms)))
        end
    end
    println("--- psi1 (1LPT dx,dy,dz) (a) vs (b): 1-C, amp(b/a) per shell, comp x")
    for deg in (6, 10), r in spectra_compare(res[("1", "dx", :a)], res[("1", "dx", :b)]; deg)
        @printf("  poly%-2d k=[%2d,%2d) 1-C=%.3e amp=%.5f\n", deg, r.kmin, r.kmax, r.omC, r.ampratio)
    end
    println("--- psi2 = (2LPT - 1LPT)/D^2 (a) vs (b)  (comp x)")
    p2(s) = (res[("2", "dx", s)] .- res[("1", "dx", s)])
    for deg in (6, 10), r in spectra_compare(p2(:a), p2(:b); deg)
        @printf("  poly%-2d k=[%2d,%2d) 1-C=%.3e amp=%.5f\n", deg, r.kmin, r.kmax, r.omC, r.ampratio)
    end
    for s in (:a, :b)
        r1 = sqrt(mean(sum(res[("1", c, s)] .^ 2 for c in ("dx", "dy", "dz")))); r2 = sqrt(mean(sum(p2c .^ 2 for p2c in (res[("2", c, s)] .- res[("1", c, s)] for c in ("dx", "dy", "dz")))))
        @printf("  (%s) rms|d1|=%.3e Mpc/h  rms|d2-d1|=%.3e  ratio=%.4f (= D*sig(psi2)/sig(psi1)); psi2/psi1 at D=1 equiv = %.3f\n", s, r1, r2, r2 / r1, r2 / r1 / DSTART)
    end
end

lmax = parse(Int, ARGS[1]); p1b(lmax, ARGS[2])
