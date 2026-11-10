# WP-C tests: MUSIC2 generic reader + conversions on a synthetic file (no MUSIC needed).
using Test, HDF5, ZoomLPT, Statistics

@testset "musicfields" begin
    L = 100.0; D = 0.1; A = 0.3; m = 2; nb = 4
    # write a MUSIC-style generic file: C-order [i][j][k] (k fastest), ghosts nb on each side
    function put!(f, key, xyz)       # xyz[i,j,k], x = first index; HDF5.jl needs the dims reversed
        f[key] = permutedims(xyz, (3, 2, 1))
    end
    function ghosted(core; ghostval)
        sz = size(core); g = fill(ghostval, sz .+ 2nb)
        g[nb+1:nb+sz[1], nb+1:nb+sz[2], nb+1:nb+sz[3]] .= core
        g
    end
    function make_file(path; levels, shift_garbage=true)
        h5open(path, "w") do f
            g = create_group(f, "header")
            lmin = first(levels).l; lmax = last(levels).l
            g["grid_off_x"] = UInt32[l.off[1] for l in levels]; g["grid_off_y"] = UInt32[l.off[2] for l in levels]
            g["grid_off_z"] = UInt32[l.off[3] for l in levels]
            g["grid_len_x"] = UInt32[l.n[1] for l in levels]; g["grid_len_y"] = UInt32[l.n[2] for l in levels]
            g["grid_len_z"] = UInt32[l.n[3] for l in levels]
            attributes(g)["levelmin"] = Int32(lmin); attributes(g)["levelmax"] = Int32(lmax)
            for l in levels
                for (key, fld) in l.data
                    put!(f, "level_$(lpad(l.l, 3, '0'))_DM_$key", ghosted(fld; ghostval=key == "rho" ? 0.0 : 777.0))
                end
            end
        end
    end
    # plane wave along x at cell centres of an n³ full-box level; δ(zstart)=D A cos, dx(box units)
    pw(n, l) = begin
        x = ((0:n-1) .+ 0.5) ./ n
        δ = [D * A * cos(2π * m * x[i]) for i in 1:n, j in 1:n, k in 1:n]
        d1 = [-D * A / (2π * m) * sin(2π * m * x[i]) for i in 1:n, j in 1:n, k in 1:n]
        (δ, d1)
    end
    n = 16
    δ, d1 = pw(n, 4); zero3 = zeros(n, n, n)
    # second-order piece: ψ₂,box = B sin(4π m x) along x, scaled by D² in the file
    B = 0.02
    x = ((0:n-1) .+ 0.5) ./ n
    d2extra = [D^2 * B * sin(4π * m * x[i]) for i in 1:n, j in 1:n, k in 1:n]
    mktempdir() do dir
        p1 = joinpath(dir, "one.hdf5"); p2 = joinpath(dir, "two.hdf5")
        lev(d) = [(l=4, off=(0, 0, 0), n=size(δ), data=["rho" => δ, "dx" => d, "dy" => zero3, "dz" => zero3, "potential" => δ, "vx" => d, "vy" => zero3, "vz" => zero3])]
        make_file(p1, levels=lev(d1)); make_file(p2, levels=lev(d1 .+ d2extra))
        m1 = read_music_generic(p1; boxlength=L); m2 = read_music_generic(p2; boxlength=L)
        @test m1.levelmin == 4 && m1.levelmax == 4 && m1.nbnd == 4
        l1 = music_level(m1, 4)
        @test l1.n == (n, n, n) && size(l1.fields[:delta]) == (n, n, n)
        @test maximum(abs, l1.fields[:delta] .- δ) == 0            # ghosts (777 / 0) stripped, x-axis not transposed
        @test maximum(abs, l1.fields[:dx] .- d1) == 0
        @test maximum(abs, l1.fields[:dy]) == 0
        # conversions on the analytic plane wave
        ψ1 = music_psi1(l1, L, D)
        xs = ((0:n-1) .+ 0.5) .* (L / n)
        @test maximum(abs, ψ1[:, 1, 1, 1] .- (-A * L / (2π * m)) .* sin.(2π * m .* xs ./ L)) < 1e-12
        @test maximum(abs, ψ1[:, :, :, 2:3]) == 0
        # divergence: dψ/dx = -δ(D=1)  (spectral check along x)
        kx = 2π .* [i <= n ÷ 2 ? i : i - n for i in 0:n-1] ./ L
        dψ = real.(ZoomLPT.FFTW.ifft(im .* kx .* ZoomLPT.FFTW.fft(ψ1[:, 1, 1, 1])))
        @test maximum(abs, dψ .+ music_delta(l1, D)[:, 1, 1]) < 1e-12
        ψ2 = music_psi2(music_level(m2, 4), l1, L, D)
        @test maximum(abs, ψ2[:, 1, 1, 1] .- L * B .* sin.(4π * m .* xs ./ L)) < 1e-12
        # growth factor
        @test lcdm_growth_ratio(50.0; Om=1.0, OL=0.0) ≈ 1 / 51 rtol = 1e-6
        @test 0.0249 < lcdm_growth_ratio(50.0; Om=0.3099) < 0.0251
        # unigrid: true start 0, cell origin = half a cell
        @test music_true_start(m1, 4) == (0, 0, 0)
        @test all(music_cell_origin(m1, 4) .≈ 0.5 * L / n)
    end
    # nested file: levels 4..6, shift handling, parent-relative offsets
    mktempdir() do dir
        p = joinpath(dir, "zoom.hdf5")
        n4 = 16; idx4 = [100i + 10j + k for i in 1:n4, j in 1:n4, k in 1:n4] .* 1.0
        n5 = (8, 8, 8); n6 = (12, 8, 8)
        mk(n) = fill(1.0, n)
        mkl(l, off, n, base) = (l=l, off=off, n=n, data=["rho" => base, "dx" => base .* 2, "dy" => base .* 3, "dz" => base .* 4, "potential" => base, "vx" => base, "vy" => base, "vz" => base])
        # level 5 patch at parent-offset (3,2,5) (parent=level-4 cells); level 6 at parent-offset (1,2,3) (level-5 cells)
        make_file(p, levels=[mkl(4, (0, 0, 0), (n4, n4, n4), idx4), mkl(5, (3, 2, 5), n5, mk(n5)), mkl(6, (1, 2, 3), n6, mk(n6))])
        shift = (2, 0, -3)
        m = read_music_generic(p; boxlength=10.0, shift=shift)
        @test (m.levelmin, m.levelmax) == (4, 6)
        @test music_level(m, 5).start == (6, 4, 10)                 # 2*(0+off)
        @test music_level(m, 6).start == 2 .* (music_level(m, 5).start .+ (1, 2, 3))   # 2*(start_parent+off)
        @test music_true_start(m, 5) == mod.((6, 4, 10) .- (2, 0, -3) .* 2, 32)
        @test music_true_start(m, 4) == mod.((0, 0, 0) .- (2, 0, -3), 16)
        # unshift: stored index i  ->  true index i - shift
        u = music_unshift(m, 4, music_level(m, 4).fields[:delta])
        @test u[mod(0 - 2, 16)+1, 1, mod(0 + 3, 16)+1] == music_level(m, 4).fields[:delta][1, 1, 1]
        @test music_level(m, 6).n == (12, 8, 8) && size(music_level(m, 6).fields[:dy]) == (12, 8, 8)
        @test all(music_level(m, 6).fields[:dz] .== 4.0)           # per-axis datasets kept apart
        # log parsing
        lg = joinpath(dir, "x_log.txt")
        write(lg, "foo\n- Domain will be shifted by (12, 0, -4)\nLinear growth factors: D+_target = 1, D+_start = 0.0251908\n")
        @test music_domain_shift(lg) == (12, 0, -4)
        @test music_dplus_start(lg) ≈ 0.0251908
        write(lg, "nothing here\n"); @test music_domain_shift(lg) == (0, 0, 0)
    end
end
