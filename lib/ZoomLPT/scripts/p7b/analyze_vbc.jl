# v_bc statistics of a periodic unigrid run B: sigma vs CLASS expectation (discrete mode sum + cosmic scatter), Maxwellian shape (KS), correlation function / coherence length.
#   julia -t 8 --project=lib/ZoomLPT/scripts lib/ZoomLPT/scripts/p7b/analyze_vbc.jl <rundir> <level> <L> <z> [save_h5]
include(joinpath(@__DIR__, "vbc_field.jl"))
dir = ARGS[1]; lev = parse(Int, ARGS[2]); L = parse(Float64, ARGS[3]); z = parse(Int, ARGS[4]); n = 2^lev
out = joinpath(dir, "ic.hdf5"); nm = @sprintf("level_%03d_", lev)
Fc = read_level(out, nm * "DM_rho"); Fb = read_level(out, nm * "BA_rho")
cl = read_class(z); td = cl.tb .- cl.tc
v = vel_from_fields(Fb, Fc, L); Fc = Fb = nothing
if length(ARGS) >= 5
    h5open(ARGS[5], "w") do f; for (i, c) in enumerate("xyz"); f["v$c"] = v[i]; end; f["L"] = L; f["z"] = z; end
end
sp2 = sum(abs2.(v[i]) for i in 1:3); σ_emp = sqrt(mean(sp2)); comp = [sqrt(mean(abs2, v[i])) for i in 1:3]
e = expected_v2(cl, td, L, n); σ_exp = sqrt(e.mean); rel = 0.5 * sqrt(e.var) / e.mean
@printf("z=%d L=%g n=%d: sigma_3D(empirical) = %.3f km/s ; discrete CLASS expectation = %.3f ; cosmic scatter (1 sigma) = %.1f%% ; (emp/exp-1)/scatter = %.2f\n", z, L, n, σ_emp, σ_exp, 100rel, (σ_emp / σ_exp - 1) / rel)
@printf("  component rms: %.3f %.3f %.3f (isotropy); infinite-volume CLASS sigma_bc = %.3f ; mean v = (%.3f %.3f %.3f)\n", comp..., sqrt(sigma2_cont(cl, td)), mean(v[1]), mean(v[2]), mean(v[3]))
# Maxwellian shape: speed s = |v|; for 3 gaussian components of rms sig: CDF(s) = erf(x/sqrt2) - sqrt(2/pi) x exp(-x^2/2), x = s/sig.  Subsample every (n/64)-th cell to approx independent-ish points.
function erf(x)   # Abramowitz-Stegun 7.1.26, |err| < 1.5e-7
    t = 1 / (1 + 0.3275911 * abs(x)); y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-x^2); x >= 0 ? y : -y
end
mcdf(x) = erf(x / sqrt(2)) - sqrt(2 / π) * x * exp(-x^2 / 2)
st = max(1, n ÷ 48); idx = 1:st:n
s = sort(vec(sqrt.(sp2[idx, idx, idx])) ./ sqrt(mean(sp2) / 3))
N = length(s); D = maximum(max(abs(mcdf(s[i]) - (i - 1) / N), abs(mcdf(s[i]) - i / N)) for i in 1:N)
@printf("  Maxwellian KS (shape only, rms from the data itself): D = %.4f for N = %d correlated samples\n", D, N)
q = [0.1, 0.25, 0.5, 0.75, 0.9]; @printf("  speed quantiles/sigma_comp  data: %s\n", join([@sprintf("%.3f", s[round(Int, p * N)]) for p in q], " "))
# theoretical quantiles by bisection
qt = [let lo = 0.0, hi = 6.0; for _ in 1:60; m = (lo + hi) / 2; mcdf(m) < p ? (lo = m) : (hi = m); end; lo end for p in q]
@printf("  speed quantiles/sigma_comp  Maxwell: %s\n", join([@sprintf("%.3f", x) for x in qt], " "))
# correlation function xi(r) = <v(x).v(x+r)> from |v_k|^2, radial average along the 3 axes (lattice) and CLASS prediction
function xi_axis(v, L)
    n = size(v[1], 1); acc = zeros(n)
    for i in 1:3
        c = real(ifft(abs2.(fft(Float64.(v[i]))))) ./ n^3          # autocorrelation of component i over all lags
        acc .+= [(c[j, 1, 1] + c[1, j, 1] + c[1, 1, j]) / 3 for j in 1:n]
    end
    acc
end
xi = xi_axis(v, L); r = (0:n-1) .* (L / n)
pred(rr) = sum(0.5 * (PR(cl.k[i]) * (CLIGHT * td[i] / (COSMO.h * cl.k[i]))^2 * sinc(cl.k[i] * rr / π) + PR(cl.k[i+1]) * (CLIGHT * td[i+1] / (COSMO.h * cl.k[i+1]))^2 * sinc(cl.k[i+1] * rr / π)) * log(cl.k[i+1] / cl.k[i]) for i in 1:length(cl.k)-1 if cl.k[i] >= 2π / L)
println("  r[Mpc/h]   xi_emp/xi_emp(0)   xi_CLASS(box-truncated)/xi_CLASS(0)")
p0 = pred(0.0)
for rr in (0.0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
    j = argmin(abs.(r .- rr)); j <= n ÷ 2 && @printf("   %5.1f      %8.4f          %8.4f\n", r[j], xi[j] / xi[1], pred(r[j]) / p0)
end
half = findfirst(<(0.5), xi ./ xi[1]); @printf("  coherence: first r where xi/xi(0) < 1/2 : empirical %.2f Mpc/h ; CLASS(infinite volume) :", r[half])
let rr = 0.0; while rr < 100 && (sum(0.5*(PR(cl.k[i])*(CLIGHT*td[i]/(COSMO.h*cl.k[i]))^2*sinc(cl.k[i]*rr/π)+PR(cl.k[i+1])*(CLIGHT*td[i+1]/(COSMO.h*cl.k[i+1]))^2*sinc(cl.k[i+1]*rr/π))*log(cl.k[i+1]/cl.k[i]) for i in 1:length(cl.k)-1) / sigma2_cont(cl, td)) > 0.5; rr += 0.25; end; @printf(" %.2f Mpc/h (half), \n", rr); end
