# Faster version of env.jl: z-contraction for ALL targets as one GEMM (sub reshaped (nx*ny, nz) * ez (nz, nt)).
using LinearAlgebra
function points_filtered2(F::AbstractArray{<:Complex,3}, N::Int, L::Real, qs::AbstractMatrix, radii::AbstractVector;
                          filt=Wth, tensor=true, xmax=120.0)
    nt = size(qs, 2); nr = length(radii); kf = 2π / L
    S = zeros(nt, nr); T = tensor ? zeros(nt, nr, 6) : nothing
    kint = [i <= N ÷ 2 ? i : i - N for i in 0:N-1]
    ez = ComplexF32[exp(im * kf * kint[j] * qs[3, t]) for j in 1:N, t in 1:nt]
    ey = ComplexF32[exp(im * kf * kint[j] * qs[2, t]) for j in 1:N, t in 1:nt]
    ex = [exp(im * kf * (i - 1) * qs[1, t]) for i in 1:N÷2+1, t in 1:nt]
    wx = [(i == 1 || i == N ÷ 2 + 1) ? 1.0 : 2.0 for i in 1:N÷2+1]
    F32 = ComplexF32.(F)
    for (ir, r) in enumerate(radii)
        ncut = min(N ÷ 2, ceil(Int, xmax / (kf * r)))
        jx = 1:min(N ÷ 2 + 1, ncut + 1)
        jyz = unique(vcat(0:ncut, N-ncut:N-1) .+ 1)
        ny = length(jyz); nx = length(jx)
        ezs = ez[jyz, :]; eys = ey[jyz, :]
        sub = Array{ComplexF32}(undef, nx, ny, ny)
        for comp in 1:(tensor ? 7 : 1)
            Threads.@threads for b in 1:ny
                jz = jyz[b]; kz = kint[jz] * kf
                for a in 1:ny
                    jy = jyz[a]; ky = kint[jy] * kf
                    @inbounds for i in 1:nx
                        kx = (jx[i] - 1) * kf
                        k2 = kx^2 + ky^2 + kz^2
                        w = k2 == 0 ? 0.0 : filt(sqrt(k2) * r)
                        if comp > 1 && k2 > 0
                            w *= (comp == 2 ? kx * kx : comp == 3 ? ky * ky : comp == 4 ? kz * kz :
                                  comp == 5 ? kx * ky : comp == 6 ? kx * kz : ky * kz) / k2
                        end
                        sub[i, a, b] = F32[jx[i], jy, jz] * Float32(w)
                    end
                end
            end
            G = reshape(sub, nx * ny, ny) * ezs                 # (nx*ny, nt)  -- one GEMM for all targets
            G = reshape(G, nx, ny, nt)
            out = zeros(nt)
            Threads.@threads for t in 1:nt
                H = zeros(ComplexF64, nx)
                for a in 1:ny
                    c = ComplexF64(eys[a, t]); @inbounds for i in 1:nx; H[i] += G[i, a, t] * c; end
                end
                s = 0.0
                for i in 1:nx; s += wx[jx[i]] * real(H[i] * ex[jx[i], t]); end
                out[t] = s / N^3
            end
            if comp == 1; S[:, ir] .= out else T[:, ir, comp-1] .= out end
        end
    end
    return S, T
end
