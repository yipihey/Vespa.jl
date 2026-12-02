# R7 (delta options): delta derived from the block-local displacement, delta_psi = -div psi1 (spectral on the block + guard, or 4th-order FD), against the spliced MUSIC delta.
# usage: julia -t 32 --project=../p10 delta_from_psi.jl <meta dir (levelmax = target level)> [B=64] [nblocks=2]
include(joinpath(@__DIR__, "r7_common.jl"))
B = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 64; nbl = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 2; g_ = 16
gF = P.level_geom(pm, LV); R = P.level_noise(e, gF); ref = r.data[1][LV]
lpc, lpf = lp_arrays(:psi); hfull = hpfield(R, :psi, 1.0, dxl, km)
function divspec(ψ, dx)            # -div psi, spectral on a periodic box (n^3)
    n = size(ψ[1], 1); mm = mode(n); k1 = 2π .* mm ./ (n * dx); acc = zeros(ComplexF64, n, n, n)
    for d in 1:3
        X = fft(ψ[d]); for c in 1:n, b in 1:n, a in 1:n
            idx = (a, b, c); md = (mm[a], mm[b], mm[c])[d]; kd = (k1[a], k1[b], k1[c])[d]; acc[a, b, c] += abs(md) == n ÷ 2 ? 0.0im : -im * kd * X[a, b, c]
        end
    end
    real(ifft(acc))
end
function divfd4(ψ, dx)
    n = size(ψ[1], 1); out = zeros(n, n, n)
    st(A, ax) = (A_ = circshift(A, ntuple(d -> d == ax ? -1 : 0, 3)); B_ = circshift(A, ntuple(d -> d == ax ? 1 : 0, 3)); C_ = circshift(A, ntuple(d -> d == ax ? -2 : 0, 3)); D_ = circshift(A, ntuple(d -> d == ax ? 2 : 0, 3)); (8 .* (A_ .- B_) .- (C_ .- D_)) ./ (12dx))
    # array axes are (z, y, x): psi component d = (z, y, x) with the same axis order
    for d in 1:3; out .-= st(ψ[d], d); end
    out
end
nrm(x) = sqrt(mean(abs2, x)); mrm(x) = x .- mean(x); ctr = nF[1] ÷ 2
rows = String[]
for h in (32, 48), b_ in 1:nbl
    nb = B + 2g_ + 2h; nb += mod(-nb, 4); c = (nb - (B + 2g_)) ÷ 2; Eg = B + 2g_
    oo = ntuple(_ -> ctr - nb ÷ 2 + rand(-30:30), 3); f0g = ntuple(k -> oo[k] + c, 3)           # corner of the guarded region
    gb = P.LevelGeom(gF.level, gF.level_p, (nb, nb, nb), ntuple(k -> gF.rel[k] + oo[k], 3), gF.abs0, gF.per)
    Rb = P.level_noise(e, gb); hb = hpfield(Rb, :psi, 1.0, dxl, km); I = (c+1:c+Eg, c+1:c+Eg, c+1:c+Eg)
    est = [lp_from_coarse(lpc[d], f0g, Eg) .+ hb[d][I...] for d in 1:3]
    J = (f0g[3]+1:f0g[3]+Eg, f0g[2]+1:f0g[2]+Eg, f0g[1]+1:f0g[1]+Eg); trueψ = [lpf[d][J...] .+ hfull[d][J...] for d in 1:3]
    Ji = (f0g[3]-m+1:f0g[3]-m+Eg, f0g[2]-m+1:f0g[2]-m+Eg, f0g[1]-m+1:f0g[1]-m+Eg); dref = ref[Ji...]
    cr = g_+1:g_+B
    dS = divspec(est, dxl)[cr, cr, cr]; dT = divspec(trueψ, dxl)[cr, cr, cr]; dF = divfd4(est, dxl)[cr, cr, cr]; dFT = divfd4(trueψ, dxl)[cr, cr, cr]; tr = dref[cr, cr, cr]
    e_(a) = nrm(mrm(a) .- mrm(tr)) / nrm(mrm(tr))
    push!(rows, @sprintf("L%d h=%d: -div psi_est (spectral) %.2e | FD4 %.2e || floors: -div psi_true spectral %.2e, FD4 %.2e (error of the derived delta vs the spliced MUSIC delta, rms/rms, mean removed)", LV, h, e_(dS), e_(dF), e_(dT), e_(dFT)))
end
foreach(println, rows)
