# StreamFFT tests.  CPU-reference semantics always; GPU paths A and B when CUDA is functional.
#   julia --project=lib/StreamFFT/test -t 8 lib/StreamFFT/test/runtests.jl   (own env: CUDA + FFTW + StreamFFT via [sources]; Manifests are
#   gitignored, so a fresh worktree needs `julia --project=lib/StreamFFT/test -e 'using Pkg; Pkg.instantiate()'` once.  The old header env
#   lib/ZoomLPT/scripts/gpufft works too once instantiated.)
using Test, Random, LinearAlgebra, FFTW
using StreamFFT
const HAVE_GPU = try; @eval using CUDA; CUDA.functional(); catch; false; end
relerr(a, b) = norm(a .- b) / norm(b)

@testset "StreamFFT" begin
    @testset "kept_pairs" begin
        @test StreamFFT.kept_pairs(8, 12, false) == [(1:4, 1:4), (6:8, 10:12)]
        @test StreamFFT.kept_pairs(8, 8, true) == [(1:5, 1:5)]
        @test StreamFFT.kept_pairs(12, 8, true) == [(1:4, 1:4)]
    end
    @testset "cpu engine = FFTW" begin
        Random.seed!(1); A = randn(16, 12, 10); e = StreamFFT.Engine(Float64; path=:cpu)
        @test relerr(rfft3(e, A), rfft(A)) < 1e-14
        @test relerr(irfft3(e, rfft3(e, A), 16), A) < 1e-14
    end
    @testset "multithreaded CPU FFT (cpu_mt.jl, per-thread single-threaded plans) == FFTW single-threaded" begin
        FFTW.set_num_threads(1)
        for T in (Float64, Float32), n in ((32, 40, 28), (17, 12, 9), (64, 64, 64))
            tol = T == Float64 ? 1e-13 : 2e-6
            Random.seed!(7); A = randn(T, n...)
            X = mt_rfft(A); R = rfft(A); @test relerr(X, R) < tol
            @test relerr(mt_brfft(X, n[1]), brfft(R, n[1])) < tol
            C = randn(Complex{T}, n...); @test relerr(mt_fft(C), fft(C)) < tol; @test relerr(mt_bfft(C), bfft(C)) < tol
            e = StreamFFT.Engine(T; path=:cpumt); @test relerr(rfft3(e, A), R) < tol; @test relerr(irfft3(e, rfft3(e, A), n[1]), A) < tol
        end
        mko(m, off) = [Out(zeros(m...); mult=Mult(:grad, 1; coef=0.7), off), Out(zeros(m...); mult=Mult(:tide, 1, 3), off), Out(zeros(m...); mult=Mult(:id), Q=(60, 72, 54), off=(15, 18, 13))]
        n = (20, 24, 18); P = (40, 48, 36); off = (10, 12, 9); Random.seed!(4); src = randn(n...)
        ref = mko(n, off); spectral_apply!(StreamFFT.Engine(Float64; path=:cpu), src, ref; P, off, h=0.37, filter=k -> exp(-(k / 9.0)^2))
        o = mko(n, off); spectral_apply!(StreamFFT.Engine(Float64; path=:cpumt), src, o; P, off, h=0.37, filter=k -> exp(-(k / 9.0)^2))
        for (a, b) in zip(o, ref); @test relerr(a.dest, b.dest) < 1e-13; end
    end
    HAVE_GPU || (@info "no functional GPU: GPU StreamFFT tests skipped"; return)
    mkouts(m, off) = [Out(zeros(m...); mult=Mult(:grad, 1; coef=0.7), off), Out(zeros(m...); mult=Mult(:tide, 1, 3), off),
                      Out(zeros(m...); mult=Mult(:id), Q=(60, 72, 54), off=(15, 18, 13))]
    for T in (Float64, Float32), path in (:A, :B)
        tol = T == Float64 ? 1e-13 : 5e-6
        @testset "$T path $path" begin
            Random.seed!(2); N = 32; A = randn(N, N + 8, N - 4)
            e = StreamFFT.Engine(T; budget=2^26, path, chunk=path == :B ? 5 : 0)
            X = rfft3(e, A); @test relerr(X, rfft(A)) < tol; @test StreamFFT.last_path(e) == path
            @test relerr(irfft3(e, X, N), A) < tol
            C = randn(ComplexF64, N, N, N - 4); @test relerr(fft3(e, C), fft(C)) < tol; @test relerr(ifft3(e, fft3(e, C)), C) < tol
            n = (20, 24, 18); P = (40, 48, 36); off = (10, 12, 9); src = randn(n...)
            ref = mkouts(n, off); spectral_apply!(StreamFFT.Engine(Float64; path=:cpu), src, ref; P, off, h=0.37)
            for prune in (true, false)
                o = mkouts(n, off); e2 = StreamFFT.Engine(T; budget=2^27, path, prune, chunk=path == :B ? 7 : 0)
                spectral_apply!(e2, src, o; P, off, h=0.37)
                for (a, b) in zip(o, ref); @test relerr(a.dest, b.dest) < tol; end
            end
        end
    end
    @testset "filtered apply, engine reused with a smaller block (pooled fstage larger than needed)" begin
        filt(k) = exp(-(k / 9.0)^2)
        e = StreamFFT.Engine(Float32; budget=2^26, path=:B, chunk=5)
        for (n, P, off) in (((20, 24, 18), (40, 48, 36), (10, 12, 9)), ((12, 14, 10), (24, 28, 20), (6, 7, 5)))
            Random.seed!(3); src = randn(n...)
            ref = mkouts(n, off); spectral_apply!(StreamFFT.Engine(Float64; path=:cpu), src, ref; P, off, h=0.37, filter=filt)
            o = mkouts(n, off); spectral_apply!(e, src, o; P, off, h=0.37, filter=filt)
            for (a, b) in zip(o, ref); @test relerr(a.dest, b.dest) < 5e-6; end
        end
    end
    @testset "kmul device callback (IC-fast 4) == the built-in multipliers, output groups" begin
        n = (20, 24, 18); P = (40, 48, 36); off = (10, 12, 9); h = 0.37; Random.seed!(5); src = randn(n...)
        mk() = [Out(zeros(n...); mult=Mult(:grad, 1; coef=0.7), off), Out(zeros(n...); mult=Mult(:tide, 2, 3), off), Out(zeros(n...); mult=Mult(:grad, 3), off)]
        ref = mk(); spectral_apply!(StreamFFT.Engine(Float64; path=:cpu), src, ref; P, off, h)
        # host budget: unbounded (one group of 3) and the smallest the up-front check admits (spectrum + one output): the groups are formed
        # from the outputs' bytes alone (chunk-rounded, > the estimate), so that budget gives groups of ONE (asserted via the B_groups stat)
        for T in (Float64, Float32), hbsel in (:big, :min)
            ms = [(1, 1, 0, T(0.7 * h / (2π) / prod(P))), (2, 2, 3, T(1 / prod(P))), (1, 3, 0, T(h / (2π) / prod(P)))]
            q2 = CuArray(T.(StreamFFT.qtab(P[2], false))); q3 = CuArray(T.(StreamFFT.qtab(P[3], false))); P1h = P[1] ÷ 2 + 1
            kmul = function (io, y, x, i0, c)
                code, a, b, cf = ms[io]
                q1 = CuArray(T.([i0 + i <= P1h ? (i0 + i - 1) / P[1] : 0.0 for i in 1:c]))
                y .= x .* StreamFFT.mulfac.(T, code, a, b, cf, reshape(q1, :, 1, 1), reshape(q2, 1, :, 1), reshape(q3, 1, 1, :), true)
            end
            hb = hbsel == :big ? 2^40 : estimate_bytes(T, P, n, 3).host_one_out
            o = mk(); e = StreamFFT.Engine(T; budget=2^26, path=:B, chunk=5, host_budget=hb)
            spectral_apply!(e, src, o; P, off, h, kmul)
            for (a, b) in zip(o, ref); @test relerr(a.dest, b.dest) < (T == Float64 ? 1e-13 : 5e-6); end
            @test e.stats["B_groups"] == (hbsel == :big ? 1 : 3)
            if hbsel == :big                                   # IC-fast 5: Engine(group = 1): one output per group at any host budget, same result
                o1 = mk(); e1 = StreamFFT.Engine(T; budget=2^26, path=:B, chunk=5, host_budget=hb, group=1)
                spectral_apply!(e1, src, o1; P, off, h, kmul)
                @test e1.stats["B_groups"] == 3
                @test all(a.dest == b.dest for (a, b) in zip(o1, o))
            end
        end
        @test_throws ErrorException spectral_apply!(StreamFFT.Engine(Float32; path=:A), src, mk(); P, off, h, kmul=(a...) -> nothing)
    end
    @testset "spectral_apply_fill! (IC-fast 5: spectrum producer, aliased / Float32 output store) == kmul path" begin
        P = (30, 24, 28); Random.seed!(7); src = randn(P...); P1h = P[1] ÷ 2 + 1
        for T in (Float64, Float32)
            cf = (T(0.7 / prod(P)), T(1.3 / prod(P)))
            kmul = (io, y, x, i0, c) -> (y .= x .* cf[io])
            mk() = [Out(zeros(P .- 4); off=(2, 2, 2)), Out(zeros(P...))]
            ref = mk(); spectral_apply!(StreamFFT.Engine(T; budget=2^26, path=:B, chunk=5), src, ref; P, kmul)
            Xd = CuArray{Complex{T}}(rfft(T.(src)))
            for (c, Ts, alias) in ((4, T, false), (5, Float32, false), (3, T, true), (16, Float32, true))
                nb = cld(P1h, c); len = nb * c * P[2] * P[3]
                stores = [StreamFFT.pinned_array(Complex{Ts}, len) for _ in 1:2]
                calls = Int[]
                srcf = function (xp, i0, cc, slot)
                    push!(calls, i0)
                    fill!(xp, 0); r = min(cc, P1h - i0); xp[1:r, :, :] .= Xd[i0+1:i0+r, :, :]
                end
                o = mk(); e = StreamFFT.Engine(T; budget=2^26, path=:B)
                spectral_apply_fill!(e, srcf, o; P, c, kmul, store=alias ? stores : nothing, Ts)
                @test sort(calls) == collect(0:c:(nb-1)*c)
                tol = (T == Float64 && Ts == Float64) ? 1e-13 : 5e-6
                for (a, b) in zip(o, ref); @test relerr(a.dest, b.dest) < tol; end
            end
        end
        @test fill_rows(StreamFFT.Engine(Float64; budget=20 * 2^30, path=:B), (3114, 3114, 3114)) >= 1
    end
    @testset "CUFFT handle release ordered across tasks (IC-fast warm-up race regression)" begin
        ext = Base.get_extension(StreamFFT, :StreamFFTCUDAExt)
        n = (160, 160, 160); Random.seed!(9); xh = randn(n...); x = CuArray(xh)
        ref = Array(plan_rfft(x) * x); CUDA.synchronize()
        function trial(safe; iters=40)
            ext.CUFFT_SAFE_RELEASE[] = safe
            stop = Threads.Atomic{Bool}(false)
            load = Threads.@spawn begin          # another task: same-key plans executed and dropped while in flight (GC releases the handle)
                xb = CUDA.rand(Float64, n...); k = 0
                while !stop[]
                    p = plan_rfft(xb); Xb = p * xb; p = nothing; Xb = nothing; GC.gc(false); k += 1
                end
                CUDA.synchronize(); k
            end
            bad = 0
            for _ in 1:iters
                X = plan_rfft(x) * x                        # a plan per call: pops whatever handle the cache holds
                bad += Array(X) != ref; X = nothing; GC.gc(false)
            end
            stop[] = true; fetch(load); ext.CUFFT_SAFE_RELEASE[] = true
            return bad
        end
        nbad_unsafe = trial(false)
        @info "CUFFT handle reuse across tasks: corrupted round trips without the ordered release (CUDA.jl default)" nbad_unsafe
        r0 = ext.CUFFT_RELEASES[]
        @test trial(true) == 0
        @test ext.CUFFT_RELEASES[] > r0                   # the ordered release actually ran
    end
    @testset "host-memory error" begin
        e = StreamFFT.Engine(Float32; path=:B, host_budget=1000)
        @test_throws ErrorException spectral_apply!(e, randn(Float32, 16, 16, 16), [Out(zeros(Float32, 16, 16, 16))])
    end
end
