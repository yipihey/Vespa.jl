# Stage 1c/2a (R7): FIELD-level error of the block-local build.  Noise cells (bit-identical, stage 1) -> PANPHASIA noise of the block + halo h (same K_f filters on the
# block box) -> convolution with MUSIC's T(k) (tf1.bin) x (1 - b(k)) [b = MUSIC's Meyer splice window] (+ i k/k^2 for psi1) -> centre B^3.  Reference = the same operator applied to
# the FULL level patch (periodic).  Error vs halo, for delta_HP and psi1_HP, relative to rms of the HP field and of the total (unspliced) field.
# usage: julia -t 16 --project=../p10 blocklocal_field.jl <noise dir> <level> [B=64] [nblocks=2]
using Panphasia, ZoomLPT, KernelAbstractions, FFTW, Random, Statistics, Printf
const P = Panphasia; const DD = ZoomLPT.DeepDisp
dn = ARGS[1]; l = parse(Int, ARGS[2]); B = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 64; nbl = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 2
FFTW.set_num_threads(16)
meta = P.music_meta(dn); e = P.Engine(KernelAbstractions.CPU()); Random.seed!(11)
tf = DD.read_tf_table(joinpath(dn, "tf1.bin")); L = 16384.0; dx = L / 2.0^l
Tk(k) = (u = (log(k) - tf.u0) / tf.du; i = clamp(floor(Int, u), 0, tf.n - 2); f = u - i; exp((1 - f) * tf.lt[i+1] + f * tf.lt[i+2]))
meyer(k, kmax) = (x = abs(k) / kmax * 2π; x < 2π/3 ? 1.0 : x < 4π/3 ? cos(0.5π * clamp(3x / (2π) - 1, 0.0, 1.0)) : 0.0)
kmaxp = π / (4dx)
const PTOT = Ref(0.0)
mode(n) = [i <= n ÷ 2 ? i : i - n for i in 0:n-1]
# fields of a noise array R (z,y,x) of size n^3: returns (delta_HP, psi1_HP (3), delta_full)
function fields(R)
    n = size(R, 1); m = mode(n); k1 = 2π .* m ./ (n * dx); fn = (2π)^1.5 / ((n * dx)^1.5 * n^1.5)
    X = fft(R); H = similar(X); Fl = similar(X); Ps = [similar(X) for _ in 1:3]; Pt = [similar(X) for _ in 1:3]
    Threads.@threads for c in 1:n; for b in 1:n, a in 1:n
        kz, ky, kx = k1[a], k1[b], k1[c]; kk = sqrt(kz^2 + ky^2 + kx^2)
        if kk == 0; H[a, b, c] = 0; for d in 1:3; Pt[d][a, b, c] = 0; end; Fl[a, b, c] = 0; for d in 1:3; Ps[d][a, b, c] = 0; end; continue; end
        T = Tk(kk) * fn; bw = meyer(kz, kmaxp) * meyer(ky, kmaxp) * meyer(kx, kmaxp)
        Fl[a, b, c] = X[a, b, c] * T; H[a, b, c] = X[a, b, c] * T * (1 - bw)
        for (d, (kd, md)) in enumerate(((kz, m[a]), (ky, m[b]), (kx, m[c])))
            Ps[d][a, b, c] = abs(md) == n ÷ 2 ? 0.0im : im * kd / kk^2 * H[a, b, c]; Pt[d][a, b, c] = abs(md) == n ÷ 2 ? 0.0im : im * kd / kk^2 * Fl[a, b, c]
        end
    end; end
    ptot = sqrt(sum(std(real(bfft(Pt[d])))^2 for d in 1:3))
    PTOT[] = ptot
    (real(bfft(H)), [real(bfft(p)) for p in Ps], real(bfft(Fl)))
end
g = P.level_geom(meta, l); n = g.n[1]
t0 = time(); R = P.level_noise(e, g; storage=:device); dH, pH, dF = fields(R); PT0 = PTOT[]; @printf("L%d full %d^3: %.0f s; rms delta_total %.4e  delta_HP %.4e (%.1f %%)  psi1_HP %.4e  psi1_total %.4e (HP/total %.3f)\n", l, n, time() - t0, std(dF), std(dH), 100 * std(dH)^2 / std(dF)^2, sqrt(sum(std(p)^2 for p in pH)), PTOT[], sqrt(sum(std(p)^2 for p in pH)) / PTOT[])
nrm(x) = sqrt(mean(abs2, x))
for h in (8, 16, 24, 32, 48, 64)
    nb = B + 2h; nb += mod(-nb, 4); c = (nb - B) ÷ 2; ed = Float64[]; ep = Float64[]; ept = Float64[]; edt = Float64[]
    for b in 1:nbl
        o = ntuple(_ -> rand(h+1:n-nb-1), 3); rel = ntuple(k -> g.rel[k] + o[k], 3)
        gb = P.LevelGeom(g.level, g.level_p, (nb, nb, nb), rel, g.abs0, g.per)
        Rb = P.level_noise(e, gb; storage=:device); dHb, pHb, _ = fields(Rb)
        I = (c+1:c+B, c+1:c+B, c+1:c+B); J = (o[3]+c+1:o[3]+c+B, o[2]+c+1:o[2]+c+B, o[1]+c+1:o[1]+c+B)
        push!(ed, nrm(dHb[I...] .- dH[J...]) / nrm(dH[J...])); push!(edt, nrm(dHb[I...] .- dH[J...]) / nrm(dF[J...]))
        push!(ep, sqrt(sum(nrm(pHb[d][I...] .- pH[d][J...])^2 for d in 1:3) / sum(nrm(pH[d][J...])^2 for d in 1:3))); push!(ept, sqrt(sum(nrm(pHb[d][I...] .- pH[d][J...])^2 for d in 1:3)) / PT0 * sqrt(1))
    end
    @printf("halo %3d (box %3d^3): delta_HP err/HP %s (/total %s) ; psi1_HP err/HP %s (/total psi1 %s)\n", h, nb, join([@sprintf("%.2e", x) for x in ed], " "), join([@sprintf("%.2e", x) for x in edt], " "), join([@sprintf("%.2e", x) for x in ep], " "), join([@sprintf("%.2e", x) for x in ept], " "))
end
