using ZoomLPT, FFTW, LinearAlgebra, Statistics
include("env.jl")
L = 2.0
m = read_music_generic("/zpool/nvme/data/tabel_scratch/zoomlpt/wpF/dbg7_z30/ic.hdf5"; boxlength=L, fields=[:delta])
d = music_level(m, 7).fields[:delta]; N = 128
F = rfft(d)
qs = [10 40.0; 33 7; 100 64] .* (L / N)   # two lattice points (0-based idx)
radii = [0.03, 0.1, 0.4]
S, T = points_filtered(F, N, L, qs, radii)
# reference: full-grid filtered field via irfft
kf = 2π / L
kk(n) = [(i <= N ÷ 2 ? i : i - N) * kf for i in 0:n-1]
kx = kk(N)
for (ir, r) in enumerate(radii)
    Fr = similar(F)
    for l in 1:N, j in 1:N, i in 1:N÷2+1
        k = sqrt(((i-1)*kf)^2 + kx[j]^2 + kx[l]^2); Fr[i, j, l] = k == 0 ? 0 : F[i, j, l] * Wth(k * r)
    end
    ref = irfft(Fr, N)
    # tensor xz comp
    Fxz = similar(F)
    for l in 1:N, j in 1:N, i in 1:N÷2+1
        kxx=(i-1)*kf; k2 = kxx^2 + kx[j]^2 + kx[l]^2; k = sqrt(k2)
        Fxz[i, j, l] = k == 0 ? 0 : F[i, j, l] * Wth(k * r) * kxx * kx[l] / k2
    end
    refxz = irfft(Fxz, N)
    for t in 1:2
        i0 = Int.(round.(qs[:, t] ./ (L / N))) .+ 1
        println("r=$r t=$t  S=$(S[t, ir]) ref=$(ref[i0...])   Txz=$(T[t, ir, 5]) ref=$(refxz[i0...])  trace=$(sum(T[t, ir, 1:3]))")
    end
end
