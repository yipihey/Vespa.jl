# Panphasia unit tests:  <julia> -t 16 --project=lib/Panphasia/test lib/Panphasia/test/runtests.jl
#   reference data: test/data/fortran_*.bin from test/fortran_driver.c (MUSIC2-deep's compiled Fortran, music2-deep-fast); optional MUSIC noise dumps
#   (PANPHASIA_TEST_DUMP, default icfast/panphasia/small/noise) and the CUDA backend (skipped when absent).
using Test, Panphasia, KernelAbstractions, Printf
const P = Panphasia
const DESC = "[Panph1,L12,(3668,1732,3177),S1,CH-999,VESPA_P13_L16384]"
const HAVE_CUDA = get(ENV, "PANPHASIA_TEST_CUDA", "1") == "1" && (try; @eval using CUDA; CUDA.functional(); catch; false; end)
datafile(f) = joinpath(@__DIR__, "data", f)
readcells(f, n) = reshape(reinterpret(Float64, read(datafile(f))), 9, n[3], n[2], n[1])    # [9][kk][jj][ii] -> (9, z, y, x)

@testset "Panphasia" begin
    tab = P.RNGTables()
    @testset "RNG: jumps" begin
        # the power-table jump == plain powers of X (any composition of the exact mod-M polynomial arithmetic gives the same residue)
        for (l, x, y, z) in ((3, 5, 2, 7), (20, 123456, 98765, 4321), (39, Int64(2)^38 + 17, Int64(3)^20, Int64(2)^30 - 1))
            n = big(64) * (big(x) * big(4)^l + big(y) * big(2)^l + big(z))
            @test P.cell_poly(tab.jump, l, Int64(x), Int64(y), Int64(z)) == P.polypow(P.POLY_X, n)
        end
        # sequential stream: the cell after (l, x, y, z) starts 64 draws later
        w = P.boost(tab.levstart[6], P.cell_poly(tab.jump, 5, 3, 4, 5))
        for _ in 1:64; w, _ = P.mrg_next(w); end
        @test w == P.boost(tab.levstart[6], P.cell_poly(tab.jump, 5, 3, 4, 6))
    end
    @testset "scalar reference == Fortran" begin
        a = readcells("fortran_L32.bin", (6, 6, 6)); nb = 0
        for ii in 0:5, jj in 0:5, kk in 0:5
            r = P.cell_props_ref(tab, 32, Int64(3668) << 20 + 1000 + ii, Int64(1732) << 20 + 2001 + jj, Int64(3177) << 20 + 3002 + kk)
            nb += count(f -> r[f] !== a[f, kk+1, jj+1, ii+1], 1:9)
        end
        @test nb == 0
    end
    e = P.Engine(KernelAbstractions.CPU())
    geoms = [("fortran_L32.bin", P.LevelGeom(20, 32, (6, 6, 6), (1000, 2001, 3002), (Int64(3668) << 20, Int64(1732) << 20, Int64(3177) << 20), Int64(1) << 20)),
             ("fortran_L40.bin", P.LevelGeom(28, 40, (4, 6, 8), (134274080, 134159616, 134484640), (Int64(3668) << 28, Int64(1732) << 28, Int64(3177) << 28), Int64(1) << 28)),
             ("fortran_wrap_L15.bin", P.LevelGeom(3, 15, (8, 8, 8), (5, 3, 7), (Int64(3668) << 3, Int64(1732) << 3, Int64(3177) << 3), Int64(8)))]
    @testset "KA CPU cell fields == Fortran ($f)" for (f, g) in geoms
        a = readcells(f, g.n); n = g.n
        F = [zeros(n[3], n[2], n[1]) for _ in 1:9]
        P.cell_fields!(F, e, g, 0, n[1])
        @test sum(count(F[k] .!== a[k, :, :, :]) for k in 1:9) == 0
        F2 = [zeros(n[3], n[2], 2) for _ in 1:9]                      # slab of 2: same bits
        P.cell_fields!(F2, e, g, 2, 2)
        @test all(F2[k] == F[k][:, :, 3:4] for k in 1:9)
    end
    @testset "double-double log/sincos" begin
        nbad = 0; nziv = 0; zs = P.load_exceptions()
        for z in UInt32.(round.(Int, range(1, 2^31 - 1; length=200_001)))
            u = P.uz(z); a = P._m(P.TWOPI_F, u)
            nziv += (P.ziv_log(u) !== P.dd_log(u)) + (P.ziv_sincos(a) !== P.dd_sincos(a))
            exc = zs !== nothing && insorted(z, zs)
            nbad += !exc && (P._log(u) !== P.dd_log(u) || P._sincos(a) !== P.dd_sincos(a))
        end
        @test nziv == 0                                   # (exhaustive over all 2^31 Z: dev/ziv_check.jl)
        zs === nothing ? (@test_skip false) : (@test nbad == 0)
        # correctly rounded at a few points (BigFloat)
        for z in UInt32[1, 1000, 2^30, 2000000146, 2^31 - 2]
            u = P.uz(z); a = P._m(P.TWOPI_F, u)
            @test P.dd_log(u) == setprecision(() -> Float64(log(big(u))), BigFloat, 300)
            @test P.dd_sincos(a) == setprecision(() -> (Float64(sin(big(a))), Float64(cos(big(a)))), BigFloat, 300)
        end
    end
    @testset "DDTr / ZivTr on the CPU == glibc" begin
        if P.load_exceptions() !== nothing
            t = P.dd_tables()
            for (tr, g) in ((t, geoms[1][2]), (P.ZivTr(t), geoms[2][2]))
                e2 = P.Engine(KernelAbstractions.CPU(); tr); n = g.n
                F = [zeros(n[3], n[2], n[1]) for _ in 1:9]; F2 = [zeros(n[3], n[2], n[1]) for _ in 1:9]
                P.cell_fields!(F, e, g, 0, n[1]); P.cell_fields!(F2, e2, g, 0, n[1])
                @test all(F[k] == F2[k] for k in 1:9)
            end
        else
            @test_skip false
        end
    end
    @testset "spectral build: storage / slab independence (CPU)" begin
        g = P.LevelGeom(9, 21, (40, 40, 40), (424, 58, 490), (Int64(3668) << 9, Int64(1732) << 9, Int64(3177) << 9), Int64(512))   # wraps in z
        R1 = P.level_noise(e, g; storage=:device)
        R2 = P.level_noise(e, g; storage=:host, sx=6, nb=7)
        @test maximum(abs.(R1 .- R2)) < 1e-13
        @test abs(sum(abs2, R1) / length(R1) - 1) < 0.05
        R3 = P.level_noise(e, g; storage=:host, sx=6, nb=7, nspec=2)   # two-spectra mode: same bits as three
        @test R3 == R2
    end
    @testset "IC-fast 5: Float32 spectra, spectrum hand-off, blocked layout (CPU)" begin
        g = P.LevelGeom(9, 21, (40, 40, 40), (424, 58, 490), (Int64(3668) << 9, Int64(1732) << 9, Int64(3177) << 9), Int64(512))
        R = P.level_noise(e, g; storage=:device)
        for (st, ns) in ((:device, 3), (:host, 3), (:host, 2))
            R32 = P.level_noise(e, g; storage=st, nspec=ns, sx=6, nb=7, Ts=Float32)
            @test maximum(abs.(R32 .- R)) / maximum(abs.(R)) < 3e-7
            @test maximum(abs.(R32 .- R)) > 0
        end
        N = P.level_spectrum(e, g)
        X = P.FFTW.rfft(R)
        @test maximum(abs.(N .- X)) / maximum(abs.(X)) < 1e-13              # rfft(noise) == N up to round-off
        @test maximum(abs.(P.FFTW.brfft(N, 40) ./ 40^3 .- R)) < 1e-13
        @test P.level_spectrum(e, g; nspec=2) == N
        for (ns, Ts, c) in ((3, Float64, 7), (2, Float64, 5), (2, Float32, 7), (3, Float32, 21), (2, Float64, 1))
            bs = P.level_spectrum_blocked(e, g; c, Ts, nspec=ns, sx=6)
            @test length(bs.As[1]) == c * cld(21, c) * 40 * 40
            Nb = P.spectrum_from_blocked(bs)
            tol = Ts == Float64 ? 1e-13 : 3e-7
            @test maximum(abs.(Nb .- N)) / maximum(abs.(N)) < tol
        end
    end
    dump = get(ENV, "PANPHASIA_TEST_DUMP", "/zpool/nvme/data/tabel_scratch/icfast/panphasia/small/noise")
    @testset "== MUSIC noise dump (CPU)" begin
        if isfile(joinpath(dump, "meta.txt"))
            meta = P.music_meta(dump)
            for l in meta.levelmin:meta.levelmax
                g = P.level_geom(meta, l); M = P.read_music_noise(dump, l, g.n)
                R = P.level_noise(e, g)
                @test maximum(abs.(R .- M)) < 1e-13
            end
        else
            @test_skip false
        end
    end
    @testset "CUDA" begin
        if HAVE_CUDA
            be = CUDABackend(); eg = P.Engine(be)
            for (f, g) in geoms
                a = readcells(f, g.n); n = g.n
                F = [CUDA.zeros(Float64, n[3], n[2], n[1]) for _ in 1:9]
                P.cell_fields!(F, eg, g, 0, n[1])
                @test sum(count(Array(F[k]) .!== a[k, :, :, :]) for k in 1:9) == 0
            end
            g = P.LevelGeom(26, 38, (64, 64, 64), (33539684, 33568300, 33620940), (Int64(3668) << 26, Int64(1732) << 26, Int64(3177) << 26), Int64(1) << 26)
            Fc = [zeros(64, 64, 64) for _ in 1:9]; Fg = [CUDA.zeros(Float64, 64, 64, 64) for _ in 1:9]
            P.cell_fields!(Fc, e, g, 0, 64); P.cell_fields!(Fg, eg, g, 0, 64)
            @test sum(count(Array(Fg[k]) .!== Fc[k]) for k in 1:9) == 0
            Rc = P.level_noise(e, g); Rg = P.level_noise(eg, g; storage=:device); Rh = P.level_noise(eg, g; storage=:host, sx=10, nb=9)
            @test maximum(abs.(Rg .- Rc)) < 1e-13
            @test maximum(abs.(Rh .- Rc)) < 1e-13
            @test P.level_noise(eg, g; storage=:host, sx=10, nb=9, nspec=2) == Rh
            # IC-fast 5 on the device: Float32 storage, the hand-off spectrum, the blocked layout (== CPU to round-off)
            @test maximum(abs.(P.level_noise(eg, g; storage=:host, sx=10, nb=9, Ts=Float32) .- Rc)) / maximum(abs.(Rc)) < 3e-7
            @test maximum(abs.(P.level_noise(eg, g; storage=:device, Ts=Float32) .- Rc)) / maximum(abs.(Rc)) < 3e-7
            Nc = P.level_spectrum(e, g); Ng = Array(P.level_spectrum(eg, g))
            @test maximum(abs.(Ng .- Nc)) / maximum(abs.(Nc)) < 1e-13
            for (ns, Ts) in ((2, Float32), (3, Float64))
                Nb = P.spectrum_from_blocked(P.level_spectrum_blocked(eg, g; c=6, Ts, nspec=ns, sx=10))
                @test maximum(abs.(Nb .- Nc)) / maximum(abs.(Nc)) < (Ts == Float32 ? 3e-7 : 1e-13)
            end

            if isfile(joinpath(dump, "meta.txt"))
                meta = P.music_meta(dump)
                for l in meta.levelmin:meta.levelmax
                    g = P.level_geom(meta, l)
                    @test maximum(abs.(P.level_noise(eg, g) .- P.read_music_noise(dump, l, g.n))) < 1e-13
                end
            end
        else
            @test_skip false
        end
    end
end
