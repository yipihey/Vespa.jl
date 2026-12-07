using FFTW, Random, Printf, Statistics
# 1D toy: own-band field (1-w(f)) T(f) N(f) on a periodic box of n cells holding the same noise as the reference (large box); error vs distance d to the box edge
nref = 1 << 19; n = 1 << 12; fa, fb = 1/24, 1/12
nuL(t) = clamp(t, 0.0, 1.0); s(t) = t <= 0 ? 0.0 : exp(-1 / t); nuS(t) = t <= 0 ? 0.0 : t >= 1 ? 1.0 : s(t) / (s(t) + s(1 - t))
w(f, nu) = (a = abs(f); a < fa ? 1.0 : a < fb ? cos(0.5π * nu((a - fa) / (fb - fa))) : 0.0)
T(f) = 1 / (abs(f) + 1e-3)
function field(noise, nu); N = length(noise); F = fft(noise); f = fftfreq(N); real(ifft(F .* [(1 - w(x, nu)) * T(x) for x in f])); end
D = Dict(:meyerC1 => zeros(n), :smoothCinf => zeros(n)); nrep = 24
for r in 1:nrep
    rng = MersenneTwister(r); big = randn(rng, nref); i0 = nref ÷ 2
    for (nm, nu) in ((:meyerC1, nuL), (:smoothCinf, nuS))
        ref = field(big, nu)[i0+1:i0+n]; box = field(big[i0+1:i0+n], nu)
        D[nm] .+= (box .- ref) .^ 2 ./ nrep
        r == 1 && (D[Symbol(nm, :_ref)] = [sum(ref .^ 2) / n])
    end
end
for nm in (:meyerC1, :smoothCinf)
    rr = sqrt(D[Symbol(nm, :_ref)][1]); @printf("%s (ref rms %.3f): rel rms error vs d (cells from the left edge):", nm, rr)
    for d in (2, 6, 12, 24, 48, 96, 192, 384, 768, 1536); @printf("  d=%d %.2e", d, sqrt(mean(D[nm][d:d+3])) / rr); end; println()
end
