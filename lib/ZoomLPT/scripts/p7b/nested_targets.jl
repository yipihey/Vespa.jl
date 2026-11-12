# P7b validation (i): v_bc at random target locations from deep nested fields (MUSIC2-deep run B per target + DeepDisp) vs the periodic 512^3 unigrid of the whole universe.
#   julia -t 8 --project=lib/ZoomLPT/scripts lib/ZoomLPT/scripts/p7b/nested_targets.jl <zstart> <ntargets> <levelmax> [R_region=0.2] [extent_frac=0.01]
# Criteria (frozen BEFORE the run, see report): per-target |dv| <= 0.05 sigma_box (sigma_box = 25.2 km/s -> 1.3 km/s) and rms |dv| <= 0.03 sigma_box (0.8 km/s); angle < 3 deg for |v_bc| > 10 km/s.
include(joinpath(@__DIR__, "common.jl"))
using Random, HDF5, LinearAlgebra, ZoomLPT
const TF = ZoomLPT.TwoFluid; const DD = ZoomLPT.DeepDisp
z = parse(Int, ARGS[1]); nt = parse(Int, ARGS[2]); lmax = parse(Int, ARGS[3]); R = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : 0.2
ext = length(ARGS) >= 5 ? parse(Float64, ARGS[5]) : 0.01
L = 128.0; lmin = 7; cl = read_class(z); s8 = calibrate_sigma8(z)
tfB = joinpath(P7B_ROOT, "tf", "tfB_z$(z).txt"); isfile(tfB) || write_tf(tfB, cl.k; c2=cl.tc, c3=cl.tb, c7=ftot(cl))
vh = joinpath(P7B_ROOT, "uni", "vbc_uni9_z$(z).h5")
vu = h5open(f -> ntuple(i -> read(f["v" * "xyz"[i]]), 3), vh); nu = size(vu[1], 1); dxu = L / nu
rng = MersenneTwister(20261112); targets = [L .* rand(rng, 3) for _ in 1:nt]
function uni_ball(q, R)
    m = ceil(Int, R / dxu); c0 = ntuple(d -> floor(Int, q[d] / dxu), 3)           # cell containing q (0-based)
    s = zeros(3); n = 0
    for k in -m:m, j in -m:m, i in -m:m
        ((i + 0.5 - (q[1] / dxu - c0[1]))^2 + (j + 0.5 - (q[2] / dxu - c0[2]))^2 + (k + 0.5 - (q[3] / dxu - c0[3]))^2) * dxu^2 <= R^2 || continue
        ii, jj, kk = mod(c0[1] + i, nu) + 1, mod(c0[2] + j, nu) + 1, mod(c0[3] + k, nu) + 1
        for d in 1:3; s[d] += vu[d][ii, jj, kk]; end; n += 1
    end
    s ./ n
end
resf = joinpath(P7B_ROOT, "targets_z$(z)_L$(lmax).tsv"); open(resf, "w") do io; println(io, "# tid qx qy qz  nested_vbc(3)  unigrid_vbc(3)  |dv| t_music t_dd"); end
for (tid, q) in enumerate(targets)
    wd = joinpath(P7B_ROOT, "nested", "z$(z)_L$(lmax)_t$(tid)")
    conf = music_conf(wd; zstart=z, levelmin=lmin, levelmax=lmax, tf=tfB, sigma8=s8, ref_center=round.(q ./ L; digits=9), ref_extent=(ext, ext, ext))
    t0 = time(); out = run_music(conf); tm = time() - t0
    shift = ZoomLPT.music_domain_shift(joinpath(wd, "music.conf_log.txt"))
    levc = TF.load_species_levels(out, "DM_rho", lmin); levb = TF.load_species_levels(out, "BA_rho", lmin)
    fin = levc[end]; xstar = ntuple(d -> Int64(fin.start[d]) + fin.n[d] ÷ 2, 3); c = ntuple(d -> fin.n[d] ÷ 2 + 1, 3)
    t0 = time(); rc = TF.species_psi(levc, L, xstar); rb = TF.species_psi(levb, L, xstar); td = time() - t0
    cf = TF.CLIGHT_KMS / COSMO.h
    mc = TF.ball_mean(rc, L, c, R); mb = TF.ball_mean(rb, L, c, R)
    vnest = cf .* (collect(mb) .- collect(mc))
    nl = Int64(2)^fin.l; f = Int64(2)^(fin.l - lmin)
    qtrue = ntuple(d -> (mod(xstar[d] - shift[d] * f, nl) + 0.5) * L / nl, 3)       # true-frame centre of the reference cell
    vuni = uni_ball(collect(qtrue), R)
    dv = vnest .- vuni
    open(resf, "a") do io
        @printf(io, "%d %.5f %.5f %.5f  %.4f %.4f %.4f  %.4f %.4f %.4f  %.4f %.1f %.1f\n", tid, qtrue..., vnest..., vuni..., sqrt(sum(abs2, dv)), tm, td)
    end
    @printf("target %d q=(%.3f %.3f %.3f) vbc nested=(%.3f %.3f %.3f) unigrid=(%.3f %.3f %.3f) |dv|=%.3f  [music %.0fs, deepdisp %.0fs]\n", tid, qtrue..., vnest..., vuni..., norm(dv), tm, td)
    flush(stdout)
end
