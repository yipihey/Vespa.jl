# ic-l29: the DELTA STORE (mmap-backed level arrays for music_conv / music_conv_finish / music_conv_fields): results BIT-IDENTICAL to the in-memory path, on a synthetic 3-level MUSIC hierarchy (CPU backend, Float64).
#   julia -t 8 --project=<env with ZoomLPT> test_convstore.jl
using Test, KernelAbstractions, Random, FFTW
import ZoomLPT; const ZL = ZoomLPT; const DD = ZL.DeepDisp
FFTW.set_num_threads(4)
dir = mktempdir(); sdir = mktempdir()
open(joinpath(dir, "meta.txt"), "w") do io
    println(io, "levelmin 5\nlevelmax 7\nboxlength 100.0\nmargin 4")
    println(io, "L 5 0 0 0 0 0 0 32 32 32 0 0 0 0 0 0 32 32 32")
    println(io, "L 6 8 8 8 16 16 16 32 32 32 9 9 9 18 18 18 28 28 28")
    println(io, "L 7 8 8 8 40 40 40 32 32 32 7 7 7 42 42 42 28 28 28")
end
n = 3000; lk = range(log(1e-2), log(1e2); length = n)
open(joinpath(dir, "tf1.bin"), "w") do io; write(io, [log(1e-2), log(1e2), Float64(n)]); write(io, exp.(-0.75 .* lk) .* (1 .+ exp.(lk) .^ 2) .^ -0.5); end
noise = (l, np) -> randn(MersenneTwister(100 + l), np[3], np[2], np[1])
be = KernelAbstractions.CPU()
a = DD.music_conv(dir; backend = be, T = Float64, wait = false, noise)
st = DD.ConvStore(sdir)
b = DD.music_conv(dir; backend = be, T = Float64, wait = false, noise, alloc = st)
@testset "delta store: music_conv + finish bit-identical" begin
    for l in 5:7; @test b.data[1][l] == a.data[1][l]; end
    @test all(f -> endswith(f, ".f64"), readdir(sdir)) && !isempty(readdir(sdir))
    fa = DD.music_conv_finish(a.meta, a.data[1]); fb = DD.music_conv_finish(b.meta, b.data[1]; alloc = st)
    for l in 5:7; @test size(fb[l]) == size(fa[l]) && fb[l] == fa[l]; end
    @test length(readdir(sdir)) < 8          # the raw levels and the padded temporaries were released as they were consumed
end
@testset "delta store: music_conv_fields bit-identical" begin
    ma = ZL.music_conv_fields(dir; backend = be, T = Float64, wait = false, noise)
    sdir2 = mktempdir(); st2 = DD.ConvStore(sdir2)
    mb = ZL.music_conv_fields(dir; backend = be, T = Float64, wait = false, noise, store = st2)
    for (x, y) in zip(ma.fields[1].levels, mb.fields[1].levels); @test x.fields[:delta] == y.fields[:delta]; end
    @test st2.peak > 0
end
