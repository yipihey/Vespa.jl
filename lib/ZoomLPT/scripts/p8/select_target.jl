# P8 item 2: select the P4b microhalo target directly from the deep LINEAR field of the PANPHASIA universe (no N-body stages).
#   Walk down the nested hierarchy R_0 = 1 Mpc/h > R_1 > ... > R_L = 1.2e-6 Mpc/h (top-hat radii, ratio ~5.7).  At every stage a MUSIC2-deep run (same descriptor, camb_file with the WIMP cutoff) refined around the previous peak provides
#   the linear density at z_start (finest level, dx <= R_s/3); the spherical-top-hat field at R_s is formed by FFT on the patch and the HIGHEST local maximum inside the ball |x - x_{s-1}| < R_{s-1} is taken.
#   Environment constraint (stage 1, 16 Mpc/h patch): the 1 Mpc/h top-hat mean must lie within +-0.5 sigma(1 Mpc/h) of zero (typical density), and the candidate with the highest R_1 overdensity inside that mask is taken.
#   The last stage takes the local maximum NEAREST to 3.0 sigma(R_L) among those >= 2.7 sigma (the "~3 sigma" target of T. Abel).
#   julia -t 8 --project=lib/ZoomLPT/scripts select_target.jl [outdir]
using ZoomLPT, HDF5, FFTW, DelimitedFiles, Printf, TOML
include(joinpath(@__DIR__, "common8.jl"))
outdir = length(ARGS) >= 1 ? ARGS[1] : joinpath(P8ROOT, "target"); mkpath(outdir)
tf = joinpath(P8ROOT, "tf", "tf_cdm_z1000_m100_T30.txt"); sigA = parse(Float64, strip(read(joinpath(P8ROOT, "tf", "sigmaA_z1000.txt"), String)))
Dst = ZoomLPT.lcdm_growth_ratio(1000.0; Om=C8.Omega_m); s8 = sigA / Dst
A = readdlm(tf; comments=true, comment_char='#'); kt = A[:, 1]; Tt = A[:, 7] .* kt .^ 2
# sigma_th(R) of the z_start field (top-hat sphere), trapezoid in ln k on the table
sigma_th(R) = sqrt(sum(0.5 * (Δ_R(kt[i]) * Tt[i]^2 * W_th(kt[i] * R)^2 + Δ_R(kt[i+1]) * Tt[i+1]^2 * W_th(kt[i+1] * R)^2) * log(kt[i+1] / kt[i]) for i in 1:length(kt)-1))
CAPN = parse(Float64, get(ENV, "CAPN", "0.3"))
RL = 1.2e-6 * (length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 1.0)
nst = 8; ratio = (RL / 1.0)^(1 / nst); Rs = [ratio^s for s in 0:nst]                 # R_0 = 1 ... R_nst = RL
logf = open(joinpath(outdir, "select.log"), "a"); lg(args...) = (s = string(args...); println(s); println(logf, s); flush(logf))
lg("== select_target ", string(Rs), "\nsigma_th(R) (z_start field): ", join([@sprintf("R=%.3g: %.4e", R, sigma_th(R)) for R in Rs], "  "))

function tophat_smooth(d::Array{Float64,3}, dx, R)
    n = size(d); F = rfft(d)
    kx = [2π / (n[1] * dx) * i for i in 0:n[1]÷2]; ky = [2π / (n[2] * dx) * (j <= n[2] ÷ 2 ? j : j - n[2]) for j in 0:n[2]-1]; kz = [2π / (n[3] * dx) * (m <= n[3] ÷ 2 ? m : m - n[3]) for m in 0:n[3]-1]
    for m in eachindex(kz), j in eachindex(ky), i in eachindex(kx); F[i, j, m] *= W_th(R * sqrt(kx[i]^2 + ky[j]^2 + kz[m]^2)); end
    return irfft(F, n[1])
end
"local maxima (26-neighbour) of f inside `mask`"
function local_max(f, mask)
    n = size(f); out = CartesianIndex{3}[]
    for c in CartesianIndices(f)
        mask[c] || continue
        any(1 .> Tuple(c) .- 1) && continue
        (all(2 .<= Tuple(c)) && all(Tuple(c) .<= n .- 1)) || continue
        v = f[c]; ok = true
        for dz in -1:1, dy in -1:1, dx in -1:1; (dx == 0 && dy == 0 && dz == 0) && continue; f[c+CartesianIndex(dx, dy, dz)] > v && (ok = false; break); end
        ok && push!(out, c)
    end
    return out
end

function run_stage(name, center, H, Rtop; levelmax=nothing)
    dxw = Rtop / 3; lmax = levelmax === nothing ? ceil(Int, log2(BOX8 / dxw)) : levelmax
    ext = 2H / BOX8
    wd = joinpath(outdir, name)
    conf = music_conf8(wd; levelmax=lmax, tf, sigma8=s8, ref_center=Tuple(center ./ BOX8), ref_extent=(ext, ext, ext), padding=12)
    out = run_music8(conf)
    D_ = ZoomLPT.music_dplus_start(joinpath(wd, "music.conf_log.txt")); abs(D_ / Dst - 1) < 2e-4 || error("D+ mismatch $D_ vs $Dst")
    m = ZoomLPT.read_music_generic(out; boxlength=BOX8, shift=ZoomLPT.music_domain_shift(joinpath(wd, "music.conf_log.txt")), fields=(:delta,))
    lev = ZoomLPT.music_level(m, m.levelmax); dx = BOX8 / 2^m.levelmax; st = ZoomLPT.music_true_start(m, m.levelmax)
    return m, lev, dx, st, lmax
end
cellpos(st, dx, I) = ntuple(a -> (st[a] + I[a] - 0.5) * dx, 3)

# ---- stage 1: environment + R_1 peak on a 16 Mpc/h patch
global c0 = [BOX8 / 2, BOX8 / 2, BOX8 / 2]; Hs = 8.0
m, lev, dx, st, lmax = run_stage("stage1", c0, Hs, Rs[2])
δ = lev.fields[:delta]; n = size(δ)
lg(@sprintf("stage 1: level %d, dx = %.4f, patch %s, rms delta(cell) = %.3e", lmax, dx, string(n), sqrt(sum(abs2, δ) / length(δ))))
d1 = tophat_smooth(δ, dx, Rs[1]); d2 = tophat_smooth(δ, dx, Rs[2]); σ1 = sigma_th(Rs[1]); σ2 = sigma_th(Rs[2])
mask = falses(n); cen = ((n .+ 1) ./ 2); 
for c in CartesianIndices(δ)
    r = sqrt(sum(((Tuple(c) .- cen) .* dx) .^ 2)); 
    (r < Hs - 1.0 - 2.5 * Rs[1] && abs(d1[c]) < 0.5 * σ1) && (mask[c] = true)
end
lg(@sprintf("  sigma(1 Mpc/h) = %.4e, sigma(R_1=%.4f) = %.4e; typical-density cells: %d of %d", σ1, Rs[2], σ2, count(mask), length(mask)))
cand = local_max(d2, mask)
νstar(R) = 3.0 * sigma_th(R) / sigma_th(RL)          # conditional mean height (in sigma(R)) of the smoothed field around a 3 sigma(R_L) peak, for the near-scale-free spectrum
capν(R) = νstar(R) + CAPN
vals1 = [d2[c] / σ2 for c in cand]; okc = findall(v -> v <= capν(Rs[2]), vals1)
best = isempty(okc) ? cand[argmin(vals1)] : cand[okc[argmax(vals1[okc])]]
global pk = collect(cellpos(st, dx, Tuple(best)))
lg(@sprintf("  stage-1 peak: delta_R1 = %.3e = %.2f sigma(R_1); delta(1 Mpc/h) = %.2f sigma(1) ; at %s", d2[best], d2[best] / σ2, d1[best] / σ1, string(pk)))
n1_env = d1[best] / σ1
global hist = Any[(; R=Rs[2], center=pk, nsigma=d2[best] / σ2)]
# ---- stages 2..nst
for s in 2:nst
    Rprev = Rs[s]; Rcur = Rs[s+1]; H = 1.3 * Rprev + 2.5 * Rcur
    m, lev, dx, st, lmax = run_stage("stage$s", pk, H, Rcur)
    δ = lev.fields[:delta]; n = size(δ); cen = ((n .+ 1) ./ 2)
    dR = tophat_smooth(δ, dx, Rcur); σR = sigma_th(Rcur)
    # patch centre actual
    cc = ZoomLPT.music_level_center(m, m.levelmax; near=pk)
    mask = falses(n)
    for c in CartesianIndices(δ)
        x = cellpos(st, dx, Tuple(c)); r = sqrt(sum((x .- pk) .^ 2))
        (r < Rprev && sqrt(sum((x .- cc) .^ 2)) < 0.75 * H) && (mask[c] = true)
    end
    cand = local_max(dR, mask)
    if isempty(cand)      # smooth field (cutoff scale): the maximum sits at the ball edge or on a plateau -> take the largest value inside the ball
        idx = findall(mask); cand = [idx[argmax(dR[idx])]]
        lg("  (no strict local maximum inside the ball: using the largest value in the ball)")
    end
    vals = [dR[c] / σR for c in cand]
    pick = s < nst ? (okc = findall(v -> v <= νstar(Rcur) + CAPN, vals); isempty(okc) ? argmin(vals) : okc[argmax(vals[okc])]) : s == nst ? (ok = findall(v -> v >= 2.7, vals); isempty(ok) ? argmax(vals) : ok[argmin(abs.(vals[ok] .- 3.0))]) : argmax(vals)
    bc = cand[pick]; global pk = collect(cellpos(st, dx, Tuple(bc)))
    lg(@sprintf("stage %d: R = %.4e level %d dx = %.3e patch %s; %d maxima in ball R_prev; picked %.2f sigma (conditional-mean target %.2f; top of ball %.2f); at %s", s, Rcur, lmax, dx, string(n), length(cand), vals[pick], νstar(Rcur), maximum(vals), string(pk)))
    push!(hist, (; R=Rcur, center=pk, nsigma=vals[pick], ncand=length(cand), top=maximum(vals), level=lmax))
end
fin = hist[end]
lg(@sprintf("FINAL target %s ; nu(R_L) = %.3f sigma ; environment n(1 Mpc/h) = %+.3f sigma", string(fin.center), fin.nsigma, n1_env))
h5open(joinpath(outdir, "target.h5"), "w") do h
    h["center"] = fin.center; h["R"] = [x.R for x in hist]; h["nsigma"] = [x.nsigma for x in hist]; h["centers"] = reduce(hcat, [x.center for x in hist]); h["env_nsigma_1Mpc"] = n1_env
    HDF5.attributes(h)["R_L"] = RL; HDF5.attributes(h)["sigma_RL"] = sigma_th(RL)
end
