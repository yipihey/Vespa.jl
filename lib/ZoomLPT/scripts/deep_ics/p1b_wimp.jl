# P1b item 3: microhalo IC dress rehearsal: 100 Mpc/h universe, WIMP-cutoff table, nested to the free-streaming scale.
#   julia --project=.. -t 8 p1b_wimp.jl TF_cut TF_nocut [LMAX=31] [PATCH=128]
include(joinpath(@__DIR__, "deep_validate.jl")); include(joinpath(@__DIR__, "deep_tf.jl"))
function read_lev(h5, lev, name; nb=4)
    h5open(h5) do f
        a = permutedims(read(f[@sprintf("level_%03d_DM_%s", lev, name)]), (3, 2, 1)); a[nb+1:end-nb, nb+1:end-nb, nb+1:end-nb]
    end
end
tfc, tfn = ARGS[1], ARGS[2]; lmax = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 31; patch = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 128
udesc = descriptor(UL, UORG, 1, "DEEPZOOM_U100"); out = Dict()
for (tag, tf) in (("cut", tfc), ("nocut", tfn))
    wd = "/zpool/nvme/data/tabel_scratch/deepzoom/p1/p1b/wimp_L$(lmax)_$tag"; mkpath(wd)
    write_conf(joinpath(wd, "a.conf"); lmin=7, lmax, box=BOX, desc=udesc, tf, dims="$patch,$patch,$patch")
    t, rss = run_music(wd, "a.conf"); @printf("%s: lmax=%d patch=%d^3: wall %.1f s, maxRSS %.0f MB\n", tag, lmax, patch, t, rss)
    out[tag] = joinpath(wd, "ic.hdf5")
end
cell = BOX / 2.0^lmax
@printf("finest cell = %.3e Mpc/h = %.4f pc/h; patch = %.3e Mpc/h\n", cell, cell * 1e6, cell * patch)
println("sigma(delta) per level at z=100 (cut table): level, cell[pc/h], n, rms about patch mean, sqrt(var - var(2^3 block-mean)) = variance of the last octave")
for l in 8:lmax
    d = read_lev(out["cut"], l, "rho"); n = size(d)
    n1, n2, n3 = (n[1] ÷ 2) * 2, (n[2] ÷ 2) * 2, (n[3] ÷ 2) * 2
    c = d[1:n1, 1:n2, 1:n3]; bm = (c[1:2:end, 1:2:end, 1:2:end] .+ c[2:2:end, 1:2:end, 1:2:end] .+ c[1:2:end, 2:2:end, 1:2:end] .+ c[1:2:end, 1:2:end, 2:2:end] .+
                                  c[2:2:end, 2:2:end, 1:2:end] .+ c[2:2:end, 1:2:end, 2:2:end] .+ c[1:2:end, 2:2:end, 2:2:end] .+ c[2:2:end, 2:2:end, 2:2:end]) ./ 8
    last = sqrt(max(var(c) - var(bm), 0))
    (l % 3 == 1 || l >= lmax - 4) && @printf("  L%2d  %9.3e pc/h  n=%3d  rms=%.4f  octave=%.5f\n", l, BOX / 2.0^l * 1e6, n[1], std(d), last)
end
# finest-level P(k): central 64^3 cube, tensor-Legendre degree-10 polynomial removed (kills the long-mode leakage), Hann window; same phases cut vs nocut
a = read_lev(out["cut"], lmax, "rho"); b = read_lev(out["nocut"], lmax, "rho")
o = (size(a, 1) - 64) ÷ 2; a = a[o+1:o+64, o+1:o+64, o+1:o+64]; b = b[o+1:o+64, o+1:o+64, o+1:o+64]; n = 64
A = fft(window3(detrend(a, 10))); B = fft(window3(detrend(b, 10)))
kf = 2π / (n * cell); kk = [min(i - 1, n - i + 1) for i in 1:n]
kmag = [sqrt(kk[i]^2 + kk[j]^2 + kk[l]^2) for i in 1:n, j in 1:n, l in 1:n]
s = wimp_scales(); println("central 64^3: k_f=$(kf) h/Mpc, k_nyq=$(kf*n/2), k_fs=$(s.kfs)")
for (e0, e1) in ((2, 3), (3, 4), (4, 6), (6, 8), (8, 12), (12, 16), (16, 24), (24, 32))
    m = (kmag .>= e0) .& (kmag .< e1)
    pa = sum(abs2, A[m]); pb = sum(abs2, B[m])
    kw = sum(kmag[m] .* abs2.(B[m])) / pb * kf
    @printf("  k=[%2d,%2d) <k>=%.3e (k/kfs=%.2f)  P_cut/P_nocut=%.4e   |D(<k>)|^2=%.4e\n", e0, e1, kw, kw / s.kfs, pa / pb, abs(wimp_damping(kw))^2)
end
