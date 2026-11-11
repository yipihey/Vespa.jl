# GPU far field vs the cached Ewald reference (WP-D, T1 geometry Np=64, L=64, 1500 zone-N points incl. the edge):
# error vs remainder mesh size M (and R_proj), units rms g_N = D rms|psi_1|.
#   julia -t 8 --project=lib/ZoomLPT/scripts/gpu ewald_mesh.jl <sigma> <D> [Rproj ...]
using CUDA, DiscoDJNative, Serialization
include(joinpath(@__DIR__, "common.jl"))
sig = parse(Float64, ARGS[1]); D = parse(Float64, ARGS[2])
rps = length(ARGS) >= 3 ? parse.(Float64, ARGS[3:end]) : [0.0]
Np = 64; L = 64.0; h = 1.0
f0 = ZL.linear_field_from_seed(Np, L, pk_t1; seed = 3)
f = ZL.linear_field(f0.delta .* (sig / std(f0.delta)); L)
kw = (; q_c = fill(L / 2, 3), R_N = 0.25L, w = 0.16L, t = 4h, order = 3, l_max = 24)
cache = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpD/refcacheF12_$(sig)_$(D).jls"
gref, _ = deserialize(cache)
rms(a) = sqrt(mean(abs2, a))
for Rp in rps
    S = ZL.ZoomSetup(f; kw..., mesh_factor = 3, R_proj = Rp)
    zs = S.zs
    xc, _, _ = ZL.frame_center(S, D)
    Ψn = ZL.displacement(S.shapes, zs.idxN, D)
    rng = MersenneTwister(5)
    sel = sort(randperm(rng, length(zs.idxN))[1:1500])
    pts = (zs.q[:, zs.idxN] .+ Ψn)[:, sel] .- xc
    Qb = 4π * ZL.TaperProfile(zs.R_S, zs.t).Q
    dQF = sum(zs.V .* zs.wF) - (L^3 - Qb)
    gr = gref .- dQF .* pts ./ (3L^3)
    gN = D * sqrt(mean(sum(abs2, S.P[1][zs.idxN, :]; dims = 2)))
    err(alm) = (dg = ZL.eval_accel(alm, pts) .- gr; en = vec(sqrt.(sum(abs2, dg; dims = 1))); (maximum(en) / gN, rms(en) / gN))
    a_cpu, _, info = ZL.far_field(S, D)
    e = err(a_cpu)
    @printf("sigma=%.2f D=%.3f  R_proj=%.2f (R_out-t_out/2 - R_proj = %.2f = %.1f h)   CPU mf=3: max %.2e rms %.2e\n", sig, D, S.R_proj, S.R_out - S.t_out / 2 - S.R_proj, S.R_out - S.t_out / 2 - S.R_proj, e...)
    alm, _, inf = ZL.gpu_far_fields(S, [D]; mesh = :auto)
    e = err(alm[:, 1]); @printf("   GPU mesh=:auto -> M=%d (hm=%.3f h)  R_zero-R_proj = %.1f hm :  max %.2e  rms %.2e\n", inf.M, L / inf.M, (inf.infos[1].R_zero - S.R_proj) / (L / inf.M), e...)
    for M in parse.(Int, split(get(ENV, "MLIST", "192,128,96"), ","))
        try
            alm, _, inf = ZL.gpu_far_fields(S, [D]; mesh = M)
            e = err(alm[:, 1]); hm = L / M
            margin = inf.infos[1].R_zero - S.R_proj
            @printf("   GPU M=%3d (hm=%.3f h, M/Np=%.2f)  R_zero-R_proj=%.2f = %5.1f hm :  max %.2e  rms %.2e\n", M, hm, M / Np, margin, margin / hm, e...)
        catch ex
            @printf("   GPU M=%3d : %s\n", M, first(split(sprint(showerror, ex), '\n')))
        end
    end
end
