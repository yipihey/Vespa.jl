# WP-L: GPU 2LPT initial conditions for the 512^3 parent.  Requires common.jl, CUDA, DiscoDJNative, ZoomLPT, FFTW loaded.
# The CPU route (ZoomLPT.parent_ics -> nlpt_shapes, Float64) would need ~3x(3x134M x 8 B) x several temporaries and ~minutes on many cores;
# here the SAME DiscoDJNative nLPT shape fields psi_1, psi_2 (compute_core, EdS recursion, 3/2-rule de-aliasing) are computed on the GPU in Float32,
# and x, p are assembled on the host in Float64 with the formulas of ZoomLPT.parent_ics (D, dD/da from ZoomLPT.growth_D, a^3 E dD/da).
const ZL = ZoomLPT
const DJ = DiscoDJNative

load_delta() = h5open(f -> read(f["delta"]), joinpath(WL, "delta_L1_N512.h5"), "r")

"""GPU psi_1, psi_2 (host Float32, size N^3 x 3 in lattice order e = i + N(j-1) + N^2(k-1)) of the delta(D=1) field (units h^-1 Mpc)."""
function gpu_psi(delta::AbstractArray{Float64,3}; L::Real, ext::Int = 3 * size(delta, 1) ÷ 2, mode::Symbol = :fast)
    N = size(delta, 1)
    fh = rfft(delta, [3, 1, 2])
    kf(n) = [(i <= n ÷ 2 ? i : i - n) * 2π / L for i in 0:n-1]
    kx = kf(N); kz = [i * 2π / L for i in 0:N÷2]
    Threads.@threads for l in axes(fh, 3)
        for j in axes(fh, 2), i in axes(fh, 1)
            k2 = kx[i]^2 + kx[j]^2 + kz[l]^2
            fh[i, j, l] = k2 == 0 ? 0 : -fh[i, j, l] / k2
        end
    end
    fphi = CuArray(ComplexF32.(fh)); fh = nothing
    K = to_gpu(nlpt_kernels(N, L; T = Float32, ext))
    sh = compute_core(fphi, K; n_order = 2, mode)
    fphi = nothing; K = nothing
    psi = [Array(sh["psi_1"]), Array(sh["psi_2"])]
    sh = nothing; GC.gc(true); CUDA.reclaim()
    return [reshape(p, :, 3) for p in psi]
end

"""x, p, V of the parent at a_start exactly as ZoomLPT.parent_ics (cell-centred lattice q = (i-1/2)h, wrapped in [0,L)), from Float32 shapes."""
function assemble_ics(P; N::Int, L::Real, a_start::Real, Omega_m::Real)
    h = L / N; Nel = N^3
    D = ZL.growth_D(a_start; Ωm = Omega_m); Dp = ZL.growth_dDda(a_start; Ωm = Omega_m)
    pref = a_start^3 * ZL.pm_E(a_start, Omega_m) * Dp
    x = Matrix{Float64}(undef, 3, Nel); p = Matrix{Float64}(undef, 3, Nel)
    Threads.@threads for k in 0:N-1
        for j in 0:N-1, i in 0:N-1
            e = i + 1 + N * j + N^2 * k
            q1 = (i + 0.5) * h; q2 = (j + 0.5) * h; q3 = (k + 0.5) * h
            for (c, q) in ((1, q1), (2, q2), (3, q3))
                x[c, e] = q + D * Float64(P[1][e, c]) + D^2 * Float64(P[2][e, c])
                p[c, e] = pref * (Float64(P[1][e, c]) + 2D * Float64(P[2][e, c]))
            end
        end
    end
    return x, p, fill(h^3, Nel)
end
