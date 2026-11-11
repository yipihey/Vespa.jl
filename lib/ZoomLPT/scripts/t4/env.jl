# Spectral evaluation of top-hat-smoothed linear overdensity and deformation tensor at arbitrary points.
using LinearAlgebra
#   S_r(q)   = (1/N^3) sum_k  delta_k W_TH(k r) e^{i k.q}
#   T_ij,r(q)= (1/N^3) sum_k  (k_i k_j / k^2) delta_k W_TH(k r) e^{i k.q}          (trace = delta_r)
# q on the lattice convention q_j = j*L/N (0-based), same as the DiscoDJ particle lattice used for the PM ICs.
using FFTW, Printf
FFTW.set_num_threads(1)
Wth(x) = x < 1e-3 ? 1 - x^2 / 10 : 3 * (sin(x) - x * cos(x)) / x^3
Wgauss(x) = exp(-x^2 / 2)

"""
    points_filtered(F, N, L, qs, radii; filt=Wth, comps=:all, xmax=120) -> (S[ntarget,nr], T[ntarget,nr,6])
F = rfft(delta) of size (N/2+1, N, N) (ComplexF32/64); qs = 3 x nt (h^-1 Mpc).  T comps: xx yy zz xy xz yz.
Modes with k r > xmax are dropped (filter amplitude <~ 3/xmax^2 there; negligible for TH).
"""
function points_filtered(F::AbstractArray{<:Complex,3}, N::Int, L::Real, qs::AbstractMatrix, radii::AbstractVector;
                         filt=Wth, tensor=true, xmax=120.0)
    nt = size(qs, 2); nr = length(radii); kf = 2π / L
    S = zeros(nt, nr); T = tensor ? zeros(nt, nr, 6) : nothing
    kint = [i <= N ÷ 2 ? i : i - N for i in 0:N-1]          # full-axis integer wavenumbers
    ez = [exp(im * kf * kint[j] * qs[3, t]) for j in 1:N, t in 1:nt]
    ey = [exp(im * kf * kint[j] * qs[2, t]) for j in 1:N, t in 1:nt]
    ex = [exp(im * kf * (i - 1) * qs[1, t]) for i in 1:N÷2+1, t in 1:nt]
    wx = [(i == 1 || i == N ÷ 2 + 1) ? 1.0 : 2.0 for i in 1:N÷2+1]
    for (ir, r) in enumerate(radii)
        ncut = min(N ÷ 2, ceil(Int, xmax / (kf * r)))
        jx = 1:min(N ÷ 2 + 1, ncut + 1)
        jyz = vcat(0:ncut, N-ncut:N-1) .+ 1; jyz = unique(jyz)
        ny = length(jyz); nx = length(jx)
        # filtered and tensor-weighted sub-arrays, one per component (scalar, then 6 tensor comps)
        ncomp = tensor ? 7 : 1
        for comp in 1:ncomp
            sub = Array{ComplexF64}(undef, nx, ny, ny)
            Threads.@threads for b in 1:ny
                jz = jyz[b]; kz = kint[jz] * kf
                for a in 1:ny
                    jy = jyz[a]; ky = kint[jy] * kf
                    for i in 1:nx
                        kx = (jx[i] - 1) * kf
                        k2 = kx^2 + ky^2 + kz^2
                        k = sqrt(k2)
                        w = k == 0 ? 0.0 : filt(k * r)
                        if comp > 1
                            w *= k2 == 0 ? 0.0 : (comp == 2 ? kx * kx : comp == 3 ? ky * ky : comp == 4 ? kz * kz :
                                                  comp == 5 ? kx * ky : comp == 6 ? kx * kz : ky * kz) / k2
                        end
                        sub[i, a, b] = F[jx[i], jy, jz] * w
                    end
                end
            end
            out = zeros(nt)
            Threads.@threads for t in 1:nt
                G = zeros(ComplexF64, nx, ny)
                ezt = ez[jyz, t]; eyt = ey[jyz, t]
                for b in 1:ny
                    c = ezt[b]
                    @inbounds for a in 1:ny, i in 1:nx
                        G[i, a] += sub[i, a, b] * c
                    end
                end
                H = zeros(ComplexF64, nx)
                for a in 1:ny
                    c = eyt[a]
                    @inbounds for i in 1:nx; H[i] += G[i, a] * c; end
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

"Sorted eigenvalues (descending) of the symmetric tensor from comps xx yy zz xy xz yz."
function eig3(t)
    M = [t[1] t[4] t[5]; t[4] t[2] t[6]; t[5] t[6] t[3]]
    return sort(eigvals(Symmetric(M)); rev=true)
end
