# Step 4a: the C-infinity splice ramp vs MUSIC's linear one (1-D, same transition band, same blend formula (1-b) F + b C with b = cos(pi/2 nu)).
#   julia test_cinf_window.jl
using Printf, FFTW
step(t) = t <= 0 ? 0.0 : t >= 1 ? 1.0 : (a = exp(-1 / t); b = exp(-1 / (1 - t)); a / (a + b))
meyer(k, kmax, cinf) = (x = abs(k) / kmax * 2π; x < 2π / 3 ? 1.0 : x < 4π / 3 ? (t = 3x / (2π) - 1; cos(0.5π * (cinf ? step(t) : t))) : 0.0)
# identities: nu(t) + nu(1-t) = 1; band edges
@printf("max |s(t)+s(1-t)-1| = %.2e   s(0)=%g s(1)=%g\n", maximum(abs(step(t) + step(1 - t) - 1) for t in range(0, 1, 1001)), step(0.0), step(1.0))
# band power weights for uncorrelated coarse/fine modes ((1-b)^2 + b^2) and for the common (correlated) part ((1-b) + b = 1): integral over the transition band (kmax = nc/4 = 32)
kmax = 32.0; ks = range(0, 1.5kmax, 20001)
for cinf in (false, true)
    b = meyer.(ks, kmax, cinf)
    band = [(2π / 3 <= k / kmax * 2π < 4π / 3) for k in ks]
    wu = sum(((1 .- b).^2 .+ b.^2)[band]) / count(band)
    @printf("%-6s band-mean (1-b)^2+b^2 = %.5f   (correlated part: exactly 1)   mean b over band %.5f\n", cinf ? "cinf" : "meyer", wu, sum(b[band]) / count(band))
end
# real-space tail of the window (1-D) on a periodic grid of N=1024 cells, kmax = N/4 / 4 -> coarse nc = 128: kernel w(x) = IFFT[b(k)]; tail envelope at distance d cells
N = 1024; nc = 256
for cinf in (false, true)
    b = [meyer(k <= N ÷ 2 ? k : k - N, nc ÷ 4, cinf) for k in 0:N-1]
    w = real(ifft(b)); w ./= w[1]
    tail(d) = maximum(abs, w[d+1:d+8])
    @printf("%-6s |w(d)|/w(0): d=8 %.1e  16 %.1e  32 %.1e  64 %.1e  96 %.1e  190 %.1e\n", cinf ? "cinf" : "meyer", tail(8), tail(16), tail(32), tail(64), tail(96), tail(190))
end
