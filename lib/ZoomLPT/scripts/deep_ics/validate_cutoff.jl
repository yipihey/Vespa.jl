# Task 3 validation: MUSIC2 unigrid periodic box straddling k_fs, with and without the WIMP cutoff table.
#   julia --project=.. -t 8 validate_cutoff.jl TF_cut TF_nocut [m_GeV=100] [Tkd=30]
# (a) mode-by-mode ratio delta_cut/delta_nocut (same PANPHASIA phases) vs the analytic |D(k)| (constant = sigma_8 renorm)
# (b) shell-averaged P(k) of the cut run vs MUSIC's input_powerspec.txt (P_cdm column)
include(joinpath(@__DIR__, "deep_validate.jl")); include(joinpath(@__DIR__, "deep_tf.jl"))
tfc, tfn = ARGS[1], ARGS[2]
m = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 100.0; Tkd = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : 30.0
box = 1.0e-4; lmin = 8; N = 2^lmin
wd = "/zpool/nvme/data/tabel_scratch/deepzoom/p1/val/cutoff"; mkpath(joinpath(wd, "cut")); mkpath(joinpath(wd, "nocut"))
desc = descriptor(UL, UORG, 1, "DEEPZOOM_U100")
fields = Dict()
for (tag, tf) in (("cut", tfc), ("nocut", tfn))
    write_conf(joinpath(wd, tag, "c.conf"); lmin, lmax=lmin, box, desc, tf)
    t, rss = run_music(joinpath(wd, tag), "c.conf"); @printf("%s: %.1f s, %.0f MB\n", tag, t, rss)
    fields[tag] = read_rho(joinpath(wd, tag, "ic.hdf5"), lmin)
end
kf = 2π / box; s = wimp_scales(; m_GeV=m, Tkd_MeV=Tkd)
@printf("box=%.1e Mpc/h: k_f=%.3e k_nyq=%.3e h/Mpc; k_fs=%.3e k_d=%.3e\n", box, kf, kf * N / 2, s.kfs, s.kd)
A = fft(fields["cut"]); B = fft(fields["nocut"])
kk = [min(i - 1, N - i + 1) for i in 1:N]
println("(a) |delta_cut/delta_nocut| per shell (median) vs |D|*const ; (b) P_cut shell / MUSIC input P")
rat = Float64[]; Dk = Float64[]; edges = [1, 4, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128]
ps = readlines(joinpath(wd, "cut", "input_powerspec.txt")); Pin = [parse.(Float64, split(l))[1:2] for l in ps if !startswith(l, "#")]
kin = first.(Pin); Pc = last.(Pin)
ps2 = readlines(joinpath(wd, "nocut", "input_powerspec.txt")); Pnc = [parse.(Float64, split(l))[2] for l in ps2 if !startswith(l, "#")]
rows = []
for e in 1:length(edges)-1
    idx = [(i, j, l) for i in 1:N, j in 1:N, l in 1:N if (kmag = sqrt(kk[i]^2 + kk[j]^2 + kk[l]^2); edges[e] <= kmag < edges[e+1] && kmag > 0)]
    isempty(idx) && continue
    ks = [sqrt(kk[i]^2 + kk[j]^2 + kk[l]^2) for (i, j, l) in idx]; kmean = mean(ks) * kf
    r = [abs(A[CartesianIndex(i)]) / abs(B[CartesianIndex(i)]) for i in idx]
    D = abs(wimp_damping(kmean; m_GeV=m, Tkd_MeV=Tkd))
    Pm = mean(abs2(A[CartesianIndex(i)]) for i in idx) / N^3          # delta^2 per mode
    Pn = mean(abs2(B[CartesianIndex(i)]) for i in idx) / N^3
    push!(rows, (kmean, median(r), D, Pm, Pn, length(idx)))
end
c = rows[1][2] / rows[1][3]
Pref = Ref(NaN)
for (kmean, r, D, Pm, Pn, nm) in rows
    j = argmin(abs.(log.(kin) .- log(kmean))); Pi = Pc[j]
    isnan(Pref[]) && (Pref[] = Pm / Pi)
    @printf("  k=%.3e (k/kfs=%.3f) N=%6d  median|cut/nocut|/const=%.4e  |D|=%.4e  ratio=%.4f   P_meas(cut)/P_in(cut)=%.4e  P_meas(nocut)/P_in(nocut)=%.4e\n",
            kmean, kmean / s.kfs, nm, r / c, D, r / c / D, Pm / Pi, Pn / Pnc[j])
end
