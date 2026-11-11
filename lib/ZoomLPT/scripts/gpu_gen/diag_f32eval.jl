using DiscoDJNative, FFTW
include(joinpath(@__DIR__, "common.jl"))
geom = Symbol(ARGS[1]); Np = parse(Int, ARGS[2]); D = parse(Float64, ARGS[3])
f, kw = geometry(geom, Np)
S = ZL.ZoomSetup(f; kw..., mesh_factor = 3)
zs = S.zs; V = zs.V; lmax = S.l_max
xc, _, _ = ZL.frame_center(S, D); shift = xc .- zs.q_c
Ψ = ZL._displacement(S.P, zs.idxF, D); Xrel = zs.q[:, zs.idxF] .- zs.q_c .+ Ψ .- shift
Xin = Xrel[:, S.inner_idx]; w = S.inner_w
a64 = ZL.interior_coeffs(Xin, V .* w; lmax)
pts = (zs.q[:, zs.idxN] .+ ZL.displacement(S.shapes, zs.idxN, D) .- xc)
gN = D * sqrt(mean(sum(abs2, S.P[1][zs.idxN, :]; dims = 2)))
e(a, b) = maximum(sqrt.(sum(abs2, ZL.eval_accel(a, pts) .- ZL.eval_accel(b, pts); dims = 1))) / gN
tab = ZL.harm_table(lmax)
ca = Float32.(tab.ca); cb = Float32.(tab.cb); fm = Float32.(tab.fm); km = Float32.(tab.km)
li(l, m) = l * l + l + m + 1
function irr32!(I, x, y, z, lmax)
    r2 = x * x + y * y + z * z; s = 1f0 / r2
    I[1] = sqrt(s)
    for m in 0:lmax
        if m > 0
            f = fm[m+1] * s; c0 = I[li(m-1, m-1)]; s0 = m > 1 ? I[li(m-1, -(m-1))] : 0f0
            I[li(m, m)] = f * (x * c0 - y * s0); I[li(m, -m)] = f * (x * s0 + y * c0)
        end
        if m < lmax
            k = km[m+1] * s
            I[li(m+1, m)] = k * z * I[li(m, m)]
            m > 0 && (I[li(m+1, -m)] = k * z * I[li(m, -m)])
        end
        for l in m+2:lmax
            i = li(l, m); a_ = ca[i] * s; b_ = cb[i] * s
            I[i] = a_ * z * I[li(l-1, m)] - b_ * I[li(l-2, m)]
            m > 0 && (j = li(l, -m); I[j] = a_ * z * I[li(l-1, -m)] - b_ * I[li(l-2, -m)])
        end
    end
    return I
end
rho0 = zs.R_S - zs.t / 2
function sumf32(; xr = true)
    acc = zeros(Float64, ZL.nlm(lmax)); I = zeros(Float32, ZL.nlm(lmax))
    for j in axes(Xin, 2)
        x = Float32(Xin[1, j] / rho0); y = Float32(Xin[2, j] / rho0); z = Float32(Xin[3, j] / rho0)
        irr32!(I, x, y, z, lmax); wj = Float32(w[j])
        for i in eachindex(acc); acc[i] += Float64(wj * I[i]); end
    end
    a = zeros(ZL.nlm(lmax))
    for l in 0:lmax, m in -l:l
        a[li(l, m)] = -V / (4π) * (m == 0 ? 1.0 : sqrt(2.0)) * rho0^(-(l + 1)) * acc[li(l, m)]
    end
    return a
end
a32 = sumf32()
@printf("Float32 per-term evaluation, Float64 accumulation, vs exact: %.2e g_N\n", e(a32, a64))
