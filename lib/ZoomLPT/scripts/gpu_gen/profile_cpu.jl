# CPU profile of one far_field(S, D) evaluation, by component.   julia -t 8 --project=lib/ZoomLPT/test profile_cpu.jl <geom> <Np> [mf]
using DiscoDJNative, FFTW
include(joinpath(@__DIR__, "common.jl"))
geom = Symbol(ARGS[1]); Np = parse(Int, ARGS[2]); mf = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 3
f, kw = geometry(geom, Np)
t_setup = @elapsed S = ZL.ZoomSetup(f; kw..., mesh_factor = mf)
@printf("setup (zone split + LPT shapes) %.2f s ; nF=%d inner=%d rem=%d N=%d S=%d\n", t_setup, length(S.zs.idxF), length(S.inner_idx), length(S.rem_idx), length(S.zs.idxN), length(S.zs.idxS))
D = 0.5
ZL.far_field(S, D)   # warm
zs = S.zs; L = S.L; V = zs.V
tm = Dict{String,Float64}()
macro T(name, ex); :(tm[$name] = get(tm, $name, 0.0) + @elapsed $(esc(ex))); end
for rep in 1:2
    empty!(tm)
    xc, _, _ = ZL.frame_center(S, D); shift = xc .- zs.q_c
    local Xrel
    @T "positions (displacement)" (Ψ = ZL._displacement(S.P, zs.idxF, D); Xrel = zs.q[:, zs.idxF] .- zs.q_c .+ Ψ .- shift)
    @T "direct interior sum" (a_dir = ZL.interior_coeffs(Xrel[:, S.inner_idx], V .* S.inner_w; lmax = S.l_max))
    M = S.mesh_factor * S.Np
    Xr = Xrel[:, S.rem_idx]
    nθ = 2S.l_max + 2; nφ = 4S.l_max + 4
    Xs, _ = ZL.sphere_quadrature(S.R_proj, nθ, nφ)
    Xabs = Xs .+ xc; Xabs .-= L .* floor.(Xabs ./ L)
    local rho, prof, Φ
    @T "remainder PCS assign" (rho = ZL._assign_periodic(mod.(Xr .+ xc, L), S.rem_w, L, M, V, S.assign_order))
    @T "remainder profile smoothing" (prof = ZL._profile_mesh(M, L, xc, S.R_out, S.t_out; R_S = zs.R_S, t = zs.t, order = S.assign_order))
    @T "remainder FFT Poisson" (Φ = ZL._poisson_periodic(rho, prof, L; deconv = S.deconv, order = S.assign_order))
    @T "remainder interp + project" (vals = ZL._interp6(Φ, Xabs, L); ZL.project_sphere(reshape(vals, nθ, nφ), S.R_proj; lmax = S.l_max))
    @T "image correction" (ZL._image_correction(S, Xrel, xc, Xs, S.R_proj, nθ, nφ))
    tot = sum(values(tm))
    println("--- rep $rep, D=$D, total $(round(tot, digits=2)) s per D node (x16 nodes = $(round(16tot, digits=1)) s)")
    for k in sort(collect(keys(tm)); by = k -> -tm[k]); @printf("  %-32s %7.3f s  %5.1f%%\n", k, tm[k], 100tm[k] / tot); end
end
# LPT shape cost
tl = @elapsed ZL.lpt_shapes(f; order = 3, k_c = Inf)
@printf("lpt_shapes (3LPT, CPU, Float64): %.2f s\n", tl)
