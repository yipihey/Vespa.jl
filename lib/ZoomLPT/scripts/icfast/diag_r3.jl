# IC-fast 3 diagnostics on the level-27 round-2 sources (prep_fast3/base/cache/src_out.jls): nested_setup profile, nested_valid_range CPU vs GPU,
# and the accuracy of the table's PCS deposits (per-element atomics / round-2 warp / round-3 segmented) against a Float64 deposit, remainder and image meshes.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=40GiB numactl --cpunodebind=6 --preferred=6 julia -t 16 --project=../p10 diag_r3.jl <src_out.jls> <run.toml>
using ZoomLPT, CUDA, Serialization, TOML, Printf, Profile, LinearAlgebra
const ZL = ZoomLPT; const EXT = Base.get_extension(ZoomLPT, :ZoomLPTCUDAExt)
LinearAlgebra.BLAS.set_num_threads(4)
cfg = TOML.parsefile(ARGS[2]); R_T = cfg["R_T"]; h_top = cfg["h_top"]; t_ = cfg["t"]
t0 = time(); src = deserialize(ARGS[1]); println(@sprintf("load %.1f s, %d elements", time() - t0, length(src)))
mp = ZL.nested_mean_psi(src, R_T)
kw = (; R_N=R_T, w=0.64 * R_T, h_top, t=t_, l_max=24, mean_psi=mp)
NS = ZL.nested_setup(src; kw...)                                   # compile
t0 = time(); NS = ZL.nested_setup(src; kw...); println(@sprintf("nested_setup %.1f s", time() - t0))
Profile.clear(); Profile.@profile ZL.nested_setup(src; kw...)
Profile.print(IOContext(stdout, :displaysize => (200, 220)); format=:flat, sortedby=:count, mincount=200, noisefloor=2)
Dg = collect(range(0.00634, 0.12785; length=120))
t0 = time(); a = ZL.nested_valid_range(NS; Dgrid=Dg); t1 = time(); b = ZL.nested_valid_range(NS; Dgrid=Dg, device=:gpu); t2 = time()
b = ZL.nested_valid_range(NS; Dgrid=Dg, device=:gpu); t3 = time()
println(@sprintf("valid_range cpu %.1f s, gpu %.1f s (warm %.1f s), identical %s", t1 - t0, t2 - t1, t3 - t2, a.R_valid == b.R_valid && a.r_N == b.r_N && a.Dmax === b.Dmax))
# ---- deposits
function k_dep64!(rho, M, n, X, W, ihm, f01, f02, f03, i01, i02, i03, fac)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j > n && return nothing
    st(u) = (i = unsafe_trunc(Int, floor(u)); f = u - i; (i - 1, ((1 - f)^3 / 6, (4 - 6f * f + 3f^3) / 6, (1 + 3f + 3f * f - 3f^3) / 6, f^3 / 6)))
    @inbounds begin
        ia, wa = st(Float64(X[j, 1] * ihm + f01)); ib, wb = st(Float64(X[j, 2] * ihm + f02)); ic, wc = st(Float64(X[j, 3] * ihm + f03))
        ww = Float64(W[j]) * Float64(fac)
        for c in 1:4, b in 1:4, a in 1:4
            CUDA.@atomic rho[mod(i01 + ia + a - 1, M) + 1, mod(i02 + ib + b - 1, M) + 1, mod(i03 + ic + c - 1, M) + 1] += ww * wc[c] * wb[b] * wa[a]
        end
    end
    return nothing
end
for D in (0.0, 0.07849)
    SR = EXT._nest_set(NS, NS.idxF[NS.rem_idx], NS.rem_w, NS.wF[NS.rem_idx]); SI = EXT._nest_set(NS, NS.idxF[NS.inner_idx], NS.inner_w, NS.wF[NS.inner_idx])
    w = ZL.order_weights(nothing, D, 2); EXT._nest_positions!(SR, w); EXT._nest_positions!(SI, w)
    xc = ZL.nested_frame(NS, D)[1]
    for (nm, S, M, Lm, c0) in (("rem", SR, 54, NS.L, xc), ("img", SI, 3 * NS.image_mesh, 3 * NS.L, xc .+ NS.L))
        hm = Lm / M; ic = floor.(Int, c0 ./ hm); fc = Float32.(c0 ./ hm .- ic); ihm = Float32(1 / hm); fac = Float32(1 / hm^3)
        args(r) = (r, M, S.n, S.X, S.W, ihm, fc..., ic..., fac)
        r64 = CUDA.zeros(Float64, M, M, M); @cuda threads = 256 blocks = cld(S.n, 256) k_dep64!(args(r64)...)
        ref = Array(r64); sc = maximum(abs, ref)
        for (kn, k) in (("atomic", EXT.k_nest_dep!), ("warp", EXT.k_nest_dep_warp!), ("seg", EXT.k_nest_dep_seg!))
            r = CUDA.zeros(Float32, M, M, M)
            tt = CUDA.@elapsed (@cuda threads = 256 blocks = cld(S.n, 256) k(args(r)...))
            x = Float64.(Array(r))
            println(@sprintf("D %.4f %s n %d M %d %-6s  max|d|/max %.2e  rms %.2e  sum rel %.2e  %.3f s", D, nm, S.n, M, kn, maximum(abs.(x .- ref)) / sc,
                             sqrt(sum(abs2, x .- ref) / sum(abs2, ref)), sum(x) / sum(ref) - 1, tt))
            CUDA.unsafe_free!(r)
        end
        CUDA.unsafe_free!(r64)
    end
    EXT._nest_free!(SR); EXT._nest_free!(SI)
end
