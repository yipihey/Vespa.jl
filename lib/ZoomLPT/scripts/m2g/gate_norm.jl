# Step 3/0: normalisation gate.  MUSIC (music-icfast / gpuref, [cosmology] normalisation = A_s) kernel tables tf1.bin (delta_matter) and tf_theta.bin (theta_matter, MUSIC's Omega
# weights (Om-Ob)/Om, Ob/Om on the Tv columns) vs the species.jl A_s kernels (dm; (cf/vfact)(w_c Gc + w_b Gb)), on the nodes of MUSIC's table below CLASS' kmax (and the file's 1.2e4).
#   julia --project=lib/ZoomLPT/scripts/p10 gate_norm.jl <noise dir>
using ZoomLPT, Printf, Statistics
import ZoomLPT; const DD = ZoomLPT.DeepDisp; const SP = ZoomLPT.Species
include(joinpath(@__DIR__, "..", "..", "src", "m2g_cosmo.jl")); using .M2GCosmo
include(joinpath(@__DIR__, "..", "p13b", "lin13.jl"))
nd = ARGS[1]; kmaxf = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 1.2e4
bg, lt = load_lin13(); a0 = 1 / 201.0; h = 0.67742; cf = 299792.458 / h
Or = omega_r_music(h=h, Tcmb=2.7255, N_ur=2.046)
vf, f = vfact_music(MusicCosmo(Omega_m=0.3099, Omega_L=0.6901, H0=67.742, Omega_r=Or), 200.0)
Om = 0.3099; Ob = 0.048891054; wc = (Om - Ob) / Om; wb = Ob / Om
tf1 = DD.read_tf_table(joinpath(nd, "tf1.bin")); tft = DD.read_tf_table(joinpath(nd, "tf_theta.bin"))
ref = tf1
NODES = parse(Int, get(ENV, "KN", "65536"))
kern(s) = SP.kernel_table(lt, s, a0; n=NODES, u1=max(SP.KERNEL_U1, tf1.u0 + tf1.du * (tf1.n - 1)), ref=tf1)
interp(tb, k) = (u = (log(k) - tb.u0) / tb.du; i0 = floor(Int, u); t = u - i0; exp((1 - t) * tb.lt[i0+1] + t * tb.lt[i0+2]))
Tdm = kern(:dm); Tgc = kern(:Gc); Tgb = kern(:Gb)
ks = [exp(tf1.u0 + tf1.du * i) for i in 0:97:tf1.n-1]; ks = filter(k -> k <= kmaxf, ks)
rd = [interp(Tdm, k) / interp(tf1, k) - 1 for k in ks]
rt = [(cf / vf) * (wc * interp(Tgc, k) + wb * interp(Tgb, k)) / interp(tft, k) - 1 for k in ks]
@printf("normalisation gate (%d nodes, k %.2e..%.2e h/Mpc): dm kernel (species A_s) / MUSIC tf1.bin - 1: rms %.3e max %.3e | theta_m kernel (MUSIC weights wc %.6f) / tf_theta.bin - 1: rms %.3e max %.3e\n", length(ks), ks[1], ks[end], sqrt(mean(abs2, rd)), maximum(abs, rd), wc, sqrt(mean(abs2, rt)), maximum(abs, rt))
# at the CLASS nodes themselves (the rows of the camb_file table; MUSIC's cspline-in-log10 and the species lin_T interpolation agree exactly there)
kc = filter(k -> k > ks[1] && k <= kmaxf, exp.(lt.lnk[:m]))
rdc = [interp(Tdm, k) / interp(tf1, k) - 1 for k in kc]; rtc = [(cf / vf) * (wc * interp(Tgc, k) + wb * interp(Tgb, k)) / interp(tft, k) - 1 for k in kc]
@printf("at the %d CLASS nodes: dm rms %.3e max %.3e | theta_m rms %.3e max %.3e | mean dm %.3e theta %.3e\n", length(kc), sqrt(mean(abs2, rdc)), maximum(abs, rdc), sqrt(mean(abs2, rtc)), maximum(abs, rtc), mean(rdc), mean(rtc))
jm = argmax(abs.(rdc)); @printf("max dm deviation at k = %.4e (node %d of %d): %.3e ; top 5 k: %s\n", kc[jm], jm, length(kc), rdc[jm], string(round.(kc[sortperm(abs.(rdc); rev=true)[1:5]]; sigdigits=3)))
@printf("vfact(radiation) %.10f f %.8f Omega_r %.6e\n", vf, f, Or)
