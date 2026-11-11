# Emulate Float32 stages of the remainder pipeline on the CPU to locate the GPU-CPU noise floor.
#   julia -t 8 --project=lib/ZoomLPT/test emu32.jl <geom> <Np> <D>
using DiscoDJNative, FFTW
include(joinpath(@__DIR__, "common.jl"))
geom = Symbol(ARGS[1]); Np = parse(Int, ARGS[2]); D = parse(Float64, ARGS[3])
f, kw = geometry(geom, Np)
S = ZL.ZoomSetup(f; kw..., mesh_factor = 3)
zs = S.zs; L = S.L; V = zs.V
xc, _, _ = ZL.frame_center(S, D); shift = xc .- zs.q_c
Ψ = ZL._displacement(S.P, zs.idxF, D)
Xrel = zs.q[:, zs.idxF] .- zs.q_c .+ Ψ .- shift
M = 3Np; hm = L / M
Xr = Xrel[:, S.rem_idx]
nθ = 2S.l_max + 2; nφ = 4S.l_max + 4
Xs, _ = ZL.sphere_quadrature(S.R_proj, nθ, nφ)
Xabs = Xs .+ xc; Xabs .-= L .* floor.(Xabs ./ L)
pts = (zs.q[:, zs.idxN] .+ ZL.displacement(S.shapes, zs.idxN, D) .- xc)
gN = D * sqrt(mean(sum(abs2, S.P[1][zs.idxN, :]; dims = 2)))
prof = ZL._profile_mesh(M, L, xc, S.R_out, S.t_out; R_S = zs.R_S, t = zs.t, order = 4)
function run(; posf32 = false, rhof32 = false, fft32 = false, samp32 = false)
    X = posf32 ? Float64.(Float32.(Xr)) : Xr
    rho = ZL._assign_periodic(mod.(X .+ xc, L), S.rem_w, L, M, V, 4)
    src = rho .- prof
    if rhof32; src = Float64.(Float32.(src)); end
    if fft32
        s32 = Float32.(src); rh = rfft(s32)
        kx, ky, kz = ZL._kaxes(M, L)
        out = similar(rh)
        for k in eachindex(kz), j in eachindex(ky), i in eachindex(kx)
            k2 = kx[i]^2 + ky[j]^2 + kz[k]^2
            out[i, k, j] = 0
        end
        for k in eachindex(kz), j in eachindex(ky), i in eachindex(kx)
            k2 = kx[i]^2 + ky[j]^2 + kz[k]^2
            out[i, j, k] = k2 == 0 ? 0f0 : Float32(-1 / k2) * rh[i, j, k]
        end
        Φ = Float64.(irfft(out, M))
    else
        Φ = ZL._poisson_periodic(rho, prof, L; deconv = false, order = 4)
        if rhof32
            Φ = ZL._poisson_periodic(Float64.(Float32.(rho .- prof)) .+ prof, prof, L; deconv = false, order = 4)
        end
    end
    vals = ZL._interp6(Φ, Xabs, L)
    samp32 && (vals = Float64.(Float32.(vals)))
    return ZL.project_sphere(reshape(vals, nθ, nφ), S.R_proj; lmax = S.l_max)
end
a0 = run()
for (nm, kws) in (("positions f32", (; posf32 = true)), ("source rho-prof f32", (; rhof32 = true)), ("FFT f32", (; fft32 = true)), ("sampled vals f32", (; samp32 = true)),
                  ("all", (; posf32 = true, rhof32 = true, fft32 = true, samp32 = true)))
    a = run(; kws...)
    dg = ZL.eval_accel(a, pts) .- ZL.eval_accel(a0, pts)
    @printf("%-22s max|Δg|/g_N = %.2e\n", nm, maximum(sqrt.(sum(abs2, dg; dims = 1))) / gN)
end
