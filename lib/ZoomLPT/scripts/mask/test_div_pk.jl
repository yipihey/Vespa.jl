# R7: P(k) and cross-correlation r(k) of div psi1 (per level, on the level's own lattice, 64^3 block, Hann) -- block-local (host path) vs dense chain level.  No CIC, no particles.
# usage: julia -t 8 --project=../p10 test_div_pk.jl <meta> <ddchain> <l0> <lt> [nblocks=3]
using Serialization, Printf, Statistics, Random, ZoomLPT, Panphasia, KernelAbstractions, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; Random.seed!(13); FFTW.set_num_threads(4)
dn, ddir, l0, lt = ARGS[1], ARGS[2], parse(Int, ARGS[3]), parse(Int, ARGS[4]); nbl = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 3
ch = BL.bl_context(dn; l_base=l0, order=1); L = 16384.0; dx = L / 2.0^lt
d0 = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l0))); ab(A, V) = [Float64.(permutedims(A[:, :, :, k] .+ Float32(V[k]), (3, 2, 1))) for k in 1:3]
ch.base[l0] = (; lo=Tuple(Int.(ch.mt.lev[l0].p_abs)), psi=ab(d0.psi, d0.V), psi2=Vector{Array{Float64,3}}(), T=Vector{Array{Float64,3}}())
# dense chain levels between l0 and lt are needed only at lt; block-local recursion starts at the base l0
dd = deserialize(joinpath(ddir, @sprintf("L%02d.jls", lt))); org = ch.mt.lev[lt].p_abs; n = dd.n; refall = ab(dd.psi, dd.V)
han = [0.5 * (1 - cos(2π * (i - 0.5) / 64)) for i in 1:64]; W = han .* reshape(han, 1, :) .* reshape(han, 1, 1, :)
mm = [i <= 32 ? i : i - 64 for i in 0:63]; k1 = 2π .* mm ./ (64 * dx)
divhat(ps) = (X = [fft(p .* W) for p in ps]; [im * (k1[a] * X[1][a, b, c] + k1[b] * X[2][a, b, c] + k1[c] * X[3][a, b, c]) for a in 1:64, b in 1:64, c in 1:64])   # psi comps are (x, y, z) = (1,2,3) on arrays (z, y, x): k1 along array axes (z, y, x) -> pair accordingly below
function dh(ps)
    # ps = (psix, psiy, psiz) each array indexed (z, y, x): d/dx acts on axis 3, d/dy axis 2, d/dz axis 1
    X = [fft(p .* W) for p in ps]; D = similar(X[1])
    for c in 1:64, b in 1:64, a in 1:64; D[a, b, c] = im * (k1[c] * X[1][a, b, c] + k1[b] * X[2][a, b, c] + k1[a] * X[3][a, b, c]); end; D
end
kk = [sqrt(k1[a]^2 + k1[b]^2 + k1[c]^2) for a in 1:64, b in 1:64, c in 1:64]; kmax = π / dx; edges = [kmax * 2.0^(-j / 2) for j in 8:-1:0]
Pn = zeros(length(edges) - 1); Pd = zeros(length(edges) - 1); Cx = zeros(length(edges) - 1); cnt = zeros(Int, length(edges) - 1)
for ib in 1:nbl
    lo = ntuple(a -> org[a] + div(n[a], 2) - 32 + rand(-40:40), 3); ix = ntuple(a -> lo[a] - org[a] + 1, 3)
    est = BL.fields_region(ch, lt, lo, lo .+ 63, [:psi])[:psi]; ref = [r[ix[3]:ix[3]+63, ix[2]:ix[2]+63, ix[1]:ix[1]+63] for r in refall]
    He = dh(est); Hd = dh(ref)
    for i in 1:length(edges)-1; m = (kk .>= edges[i]) .& (kk .< edges[i+1]); Pn[i] += sum(abs2, He[m]); Pd[i] += sum(abs2, Hd[m]); Cx[i] += real(sum(He[m] .* conj.(Hd[m]))); cnt[i] += count(m); end
end
@printf("L%d (dx = %.3e Mpc/h, Nyquist k = %.3e h/Mpc): div psi1 per k bin, block-local vs dense\n   k[h/Mpc]   P_bl/P_dense   r(k)   modes\n", lt, dx, kmax)
for i in 1:length(edges)-1; @printf("  %.3e   %.4f   %.4f  %d\n", sqrt(edges[i] * edges[i+1]), Pn[i] / Pd[i], Cx[i] / sqrt(Pn[i] * Pd[i]), cnt[i]); end
