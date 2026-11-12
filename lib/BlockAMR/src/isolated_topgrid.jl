# isolated_topgrid.jl — zero-padded (Hockney) FFT Poisson solve of the TOPGRID source:
# the isolated alternative to the periodic `fft_poisson_rfft!` used by the CICASS driver.
# OPT-IN: nothing here is called by any existing BlockAMR path.
#
# Operator.  BlockAMR's periodic topgrid solve (PoissonKernels `_greens_periodic`) is the
# continuous spectral operator Ĝ(k) = −1/k², k = 2π m / L.  The isolated kernel must have the SAME
# sub-cell behaviour (ADR-0007 "Solver matching": an unmatched kernel is 100× worse), so the
# real-space kernel is the inverse FFT of that very −1/k² on an M³ periodic grid (M ≥ 4N) with the
# −r²/(6V_M) background and the Madelung constant removed — `ZoomLPT.matched_green_octant`, reused
# verbatim.  BlockAMR's own operator is the same function, so no new kernel is invented.
#
# Layout.  Same flat layout as every topgrid array here: node (i,j,k) (0-based) at i + N(j + N k) + 1,
# cell-centred (node i sits at (i + ½)h).  Units: code length, the source is ρ/ρ̄ (NOT δ: in an isolated
# region the −1 background is the analytic hole of `ZoomHole`), φ solves ∇²φ = ρ  (source_coef = 1; the
# 3/2 Ωm a factor is applied by the caller's kick factor).  φ(x) = Σ_j G(x − x_j) ρ_j h³.
#
# The ZoomLPT-dependent construction (kernel octant + FFT plans) lives in the package extension
# BlockAMRZoomLPTExt; this file only holds the device-side solve.

"""
    IsolatedTopgrid

Device state of the zero-padded Hockney solve on an `N³` topgrid: padded size `Np`, the real
rfft-layout Green's function `Ĝ` (already multiplied by `h³/Np³`), the padded work array, the complex
spectrum and the FFT plans.  Build with [`isolated_topgrid`](@ref) (extension).
"""
struct IsolatedTopgrid{B,A,C,PF,PB,MF}
    be::B
    N::Int
    Np::Int
    h::Float64
    Ĝ::A                 # (Np÷2+1, Np, Np) Float32, includes h³/Np³
    pad::A               # (Np, Np, Np) Float32 work
    ĉ::C                 # (Np÷2+1, Np, Np) ComplexF32 work
    pf::PF               # rfft plan of `pad`
    pb::PB               # brfft plan (ĉ → pad)
    mulf::MF             # LinearAlgebra.mul!
end

"""
    isolated_topgrid(be, N, h; kernel_M = 0) -> IsolatedTopgrid

Build the isolated topgrid solver for an `N³` cell-centred topgrid of spacing `h` (code length).
Method provided by the `BlockAMRZoomLPTExt` extension (needs `using ZoomLPT`).
"""
function isolated_topgrid end

"Assemble an `IsolatedTopgrid` from a host Float64 `Ĝ` (extension helper)."
function _make_isolated(be, N::Int, Np::Int, h::Real, Ĝh::AbstractArray{<:Real,3}, pf_of, pb_of, mulf)
    Ĝ = to_device(be, Float32.(Ĝh), Float32)
    pad = device_zeros(be, Float32, (Np, Np, Np))
    ĉ = device_zeros(be, ComplexF32, (Np ÷ 2 + 1, Np, Np))
    pf = pf_of(pad); pb = pb_of(ĉ, Np)
    return IsolatedTopgrid(be, N, Np, Float64(h), Ĝ, pad, ĉ, pf, pb, mulf)
end

@kernel function _pad_in_k!(pad, @Const(ρ), N::Int32, Np::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    i = t0 % N; j = (t0 ÷ N) % N; k = t0 ÷ (N * N)
    @inbounds pad[i + Np * (j + Np * k) + Int32(1)] = ρ[t]
end
@kernel function _pad_out_k!(φ, @Const(pad), N::Int32, Np::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    i = t0 % N; j = (t0 ÷ N) % N; k = t0 ÷ (N * N)
    @inbounds φ[t] = pad[i + Np * (j + Np * k) + Int32(1)]
end

"""
    isolated_solve!(it, φ, ρ) -> φ

φ ← isolated solution of ∇²φ = ρ for the flat `N³` Float32 source `ρ` (units of ρ̄, the −1 background
NOT included) with the spectrally matched free-space kernel.  `φ` and `ρ` may not alias.
"""
function isolated_solve!(it::IsolatedTopgrid, φ, ρ)
    N = it.N; Np = it.Np
    fill!(it.pad, 0.0f0)
    _pad_in_k!(it.be)(it.pad, ρ, Int32(N), Int32(Np); ndrange = N^3)
    it.mulf(it.ĉ, it.pf, it.pad)
    it.ĉ .*= it.Ĝ
    it.mulf(it.pad, it.pb, it.ĉ)
    _pad_out_k!(it.be)(φ, it.pad, Int32(N), Int32(Np); ndrange = N^3)
    return φ
end
