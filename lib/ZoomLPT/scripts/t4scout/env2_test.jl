using ZoomLPT, FFTW, LinearAlgebra, Statistics
include("env.jl"); include("env2.jl")
L = 2.0; N = 128
m = read_music_generic("/zpool/nvme/data/tabel_scratch/zoomlpt/wpF/dbg7_z30/ic.hdf5"; boxlength=L, fields=[:delta])
d = music_level(m, 7).fields[:delta]; F = rfft(d)
qs = rand(3, 20) .* L
radii = exp.(range(log(0.01), log(0.9), length=8))
t1 = @elapsed S1, T1 = points_filtered(F, N, L, qs, radii)
t2 = @elapsed S2, T2 = points_filtered2(F, N, L, qs, radii)
t2 = @elapsed S2, T2 = points_filtered2(F, N, L, qs, radii)
println("t_old=$t1 t_new=$t2 maxdiff S=", maximum(abs.(S1 .- S2)), " T=", maximum(abs.(T1 .- T2)), " scale ", maximum(abs.(S1)))
