# IC-fast 2: the device MUSIC convolution (ZoomLPT.music_conv_fields on a MUSIC noise dump) vs MUSIC's own density_only hierarchy (generic HDF5) of the
# SAME config, per level and per transfer function.  backend: cpu (KA CPU Float64, the oracle: round-off) or cuda (Float32).
#   julia -t 16 --project=../p10 test_musicconv.jl <noise dump dir> <music ic_in.hdf5> <music ic_out.hdf5> <boxlength> [cpu|cuda]
using Test, KernelAbstractions, Printf, Statistics, FFTW
FFTW.set_num_threads(8)
import ZoomLPT; const ZL = ZoomLPT
const BE = length(ARGS) >= 5 ? ARGS[5] : "cuda"
startswith(BE, "cuda") && (using CUDA)
dir, fin, fout = ARGS[1], ARGS[2], ARGS[3]; L = parse(Float64, ARGS[4])
backend, T = BE == "cuda" ? (CUDABackend(), Float32) : BE == "cuda64" ? (CUDABackend(), Float64) : (KernelAbstractions.CPU(), Float64)
t0 = time(); r = ZL.music_conv_fields(dir; backend, T, wait=false); tconv = time() - t0
@info "music_conv_fields" BE tconv; println("times: ", r.times)
refs = [ZL.read_music_generic(f; boxlength=L, fields=(:delta,)) for f in (fin, fout)]
tol = BE == "cuda" ? 5e-6 : 3e-10            # CPU: the kernel table (2^21 nodes in log k) interpolation, ~1e-11
@testset "device MUSIC convolution ($BE) vs MUSIC density_only, per level" begin
    for (t, (m, ref)) in enumerate(zip(r.fields, refs))
        @test m.levelmin == ref.levelmin && m.levelmax == ref.levelmax
        for (a, b) in zip(m.levels, ref.levels)
            @test a.level == b.level && a.n == b.n && a.start == b.start && a.offset == b.offset
            x = a.fields[:delta]; y = b.fields[:delta]
            e = maximum(abs.(x .- y)) / maximum(abs.(y)); er = sqrt(mean(abs2, x .- y)) / sqrt(mean(abs2, y))
            @test e < tol
            @printf("tf%d level %2d  n %s  max rel %.3e  rms rel %.3e\n", t, a.level, string(a.n), e, er)
        end
    end
end
