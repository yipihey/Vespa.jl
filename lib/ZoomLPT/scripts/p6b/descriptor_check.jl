# P6b P4a step 1: verify the embedding of the T4 box in the 128 h^-1Mpc universe numerically.
#   julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen lib/ZoomLPT/scripts/p6b/descriptor_check.jl <tf_file> [sigma8] [tag]
# A nested MUSIC2-deep universe (levels 7 -> 16, PANPHASIA [Panph1,L3,(3,5,5),S2,...]) with a 0.26 h^-1Mpc level-16 patch around B1; its level-16 cells are compared with
# the T4 delta (wpL/delta_L1_N512.h5) at the cell index (universe cell) - 512 * OFFSET.  (a) shift scan: the correlation of the high-pass field peaks at zero shift only if the
# mapping is exact; (b) 1 - C and the amplitude ratio per k shell (Hann window, k in units of the cube fundamental), as P1.
include(joinpath(@__DIR__, "..", "p5_driver", "prepare_deep_zoom.jl"))
include(joinpath(@__DIR__, "p4a_common.jl"))
using FFTW
tf = ARGS[1]; sig8 = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : COSMO_T4.sigma_8; tag = length(ARGS) >= 3 ? ARGS[3] : "chk"
spec = DeepZoomSpec(; name="p4a_check", descriptor=DESC_U128, boxlength=128.0, zstart=200.0, cosmology=merge(COSMO_T4, (; sigma_8=sig8)), transfer=tf, levelmin=7, levelmax=16,
                    target=(; centre=CENTRE_U))
wd = joinpath(P4A_ROOT, "check_" * tag)
ext = 0.0021
out = run_music_job(wd; spec, levelmax=16, levelmin=7, lpt2=false, ref_center=Tuple(collect(CENTRE_U) ./ 128.0), ref_extent=(ext, ext, ext), transfer_file=tf, sigma_8=sig8, padding=16)
logf = joinpath(wd, "music.conf_log.txt")
m = ZL.read_music_generic(out; boxlength=128.0, shift=ZL.music_domain_shift(logf), fields=(:delta,))
Dm = ZL.music_dplus_start(logf)
lev = ZL.music_level(m, 16); st = ZL.music_true_start(m, 16)
println("universe: levels $(m.levelmin)..$(m.levelmax), D+ = $Dm (growth_D $(ZL.growth_D(1/201; Ωm=0.3099))), level-16 patch start (true frame) = $st, n = $(lev.n)")
δu = ZL.music_delta(lev, Dm)                      # delta(D=1), the patch in MUSIC's stored layout
# the stored layout of the patch: cell (i,j,k) of the array = true lattice index st + (i-1, ...)  (music_true_start); T4 index = true - 512*OFFSET
t4 = HDF5.h5open(joinpath(T4_ROOT, "delta_L1_N512.h5")) do h; read(h["delta"]); end
n = lev.n; lo = ntuple(a -> Int(st[a]) - 512 * OFFSET[a], 3)
println("patch occupies T4 cell indices ", lo, " .. ", lo .+ n .- 1, "  (T4 box: 0..511)")
all(lo .>= 0) && all(lo .+ n .<= 512) || error("the patch leaves the T4 box")
function hann(nn); [0.5 - 0.5 * cos(2π * (i - 0.5) / nn) for i in 1:nn]; end
# cube inside the patch, centred
nc = minimum(n) - minimum(n) % 2; nc = min(nc, 128)
c0 = ntuple(a -> (n[a] - nc) ÷ 2, 3)
cube(A, o) = A[(o[1]+1):(o[1]+nc), (o[2]+1):(o[2]+nc), (o[3]+1):(o[3]+nc)]
w = hann(nc); W3 = [w[i] * w[j] * w[k] for i in 1:nc, j in 1:nc, k in 1:nc]
function shells(a, b)
    Fa = fft(a .* W3); Fb = fft(b .* W3)
    kf = [min(i, nc - i) for i in 0:nc-1]
    nb = nc ÷ 2
    sab = zeros(nb); saa = zeros(nb); sbb = zeros(nb)
    for k in 1:nc, j in 1:nc, i in 1:nc
        kk = sqrt(kf[i]^2 + kf[j]^2 + kf[k]^2); s = round(Int, kk); (s < 1 || s > nb) && continue
        sab[s] += real(Fa[i, j, k] * conj(Fb[i, j, k])); saa[s] += abs2(Fa[i, j, k]); sbb[s] += abs2(Fb[i, j, k])
    end
    return sab ./ sqrt.(saa .* sbb), sqrt.(saa ./ sbb)
end
A = cube(δu, c0)
@printf("cube %d^3 of level-16 cells (%.3f h^-1Mpc), rms delta(D=1): universe %.4f, T4 %.4f\n", nc, nc * 128 / 2^16, sqrt(sum(abs2, A) / length(A)), sqrt(sum(abs2, cube(t4, ntuple(a -> lo[a] + c0[a], 3))) / length(A)))
println("shift scan (T4 index shift applied to the T4 cube), correlation of the fields high-passed above k >= 6 (cube units):")
function hp(a)
    F = fft(a .* W3); kf = [min(i, nc - i) for i in 0:nc-1]
    for k in 1:nc, j in 1:nc, i in 1:nc; sqrt(kf[i]^2 + kf[j]^2 + kf[k]^2) < 6 && (F[i, j, k] = 0); end
    real(ifft(F))
end
Hu = hp(A)
for sh in ((0,0,0), (1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1), (2,0,0), (0,2,0), (0,0,2))
    B = cube(t4, ntuple(a -> lo[a] + c0[a] + sh[a], 3)); Hb = hp(B)
    @printf("  shift %-10s C = %.6f\n", string(sh), sum(Hu .* Hb) / sqrt(sum(abs2, Hu) * sum(abs2, Hb)))
end
B = cube(t4, ntuple(a -> lo[a] + c0[a], 3))
C, R = shells(A, B)
println("shell  k in [s-.5,s+.5)  1-C         amplitude ratio universe/T4")
for s in 1:length(C)
    s in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48, 63) && @printf("  %3d   %.3e   %.5f\n", s, 1 - C[s], R[s])
end
