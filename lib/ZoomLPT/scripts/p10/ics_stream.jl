# P10: 2LPT ICs for the periodic parent via StreamFFT (no device nLPT: 1024^3 2LPT in f32 does not fit the card).
#   psi1 = i k/k^2 delta_hat          (Mult(:grad))      psi2_raw = grad lap^-1 S2,   S2 = sum_{a<b}(T_aa T_bb - T_ab^2),  T_ab = k_a k_b/k^2 delta_hat (Mult(:tide))
# x = q + D psi1 + D^2 c2 psi2_raw  with c2 fixed (and checked) against DiscoDJNative's compute_core at small N (`check` mode): c2 = +3/7 (verified in `check`).
# The 3/2-rule dealiasing of DiscoDJNative is NOT applied (grid P = N): the source S2 is evaluated on the N^3 grid.  The error is quantified by `check`.
# Output: WL/ics/{S,P}.f32 (3 x N^3 raw Float32, S = displacement from the cell-centred lattice in CELLS, P = a^2 dx/dt),  ics.toml
using CUDA, ZoomLPT, StreamFFT, FFTW, HDF5, Printf, Statistics, Dates
const ZL = ZoomLPT
FFTW.set_num_threads(1)

"""psi1, psi2_raw (each a Vector of 3 host N^3 Float32 arrays; units h^-1 Mpc per unit D, D^2) from delta(D=1) (Float32 N^3)."""
function psi_stream(eng, delta::Array{Float32,3}, L::Real; filter = nothing)
    N = size(delta, 1); h = L / N
    psi1 = [similar(delta) for _ in 1:3]
    T = Dict{Tuple{Int,Int},Array{Float32,3}}((a, b) => similar(delta) for a in 1:3 for b in a:3)
    outs = [StreamFFT.Out(psi1[a]; mult = StreamFFT.Mult(:grad, a)) for a in 1:3]
    append!(outs, [StreamFFT.Out(T[(a, b)]; mult = StreamFFT.Mult(:tide, a, b)) for a in 1:3 for b in a:3])
    StreamFFT.spectral_apply!(eng, delta, outs; h = h, filter)
    # StreamFFT's :grad is i (h/2pi) q/|q|^2 in grid units -> physical i k/k^2 needs the 1/(2pi/L) factor handled by `h`: validated in `check`
    S2 = similar(delta)
    Threads.@threads for i in eachindex(S2)
        t11 = T[(1, 1)][i]; t22 = T[(2, 2)][i]; t33 = T[(3, 3)][i]; t12 = T[(1, 2)][i]; t13 = T[(1, 3)][i]; t23 = T[(2, 3)][i]
        S2[i] = t11 * t22 + t11 * t33 + t22 * t33 - t12^2 - t13^2 - t23^2
    end
    empty!(T)
    psi2 = [similar(delta) for _ in 1:3]
    StreamFFT.spectral_apply!(eng, S2, [StreamFFT.Out(psi2[a]; mult = StreamFFT.Mult(:grad, a)) for a in 1:3]; h = h)   # S2 is already band-limited by the filtered T
    return psi1, psi2
end

function assemble_SP!(S, P, psi1, psi2, c2; N, L, a_start, Omega_m)
    h = L / N
    D = ZL.growth_D(a_start; Ωm = Omega_m); Dp = ZL.growth_dDda(a_start; Ωm = Omega_m)
    pref = a_start^3 * ZL.pm_E(a_start, Omega_m) * Dp
    D2 = D^2
    for c in 1:3
        p1 = vec(psi1[c]); p2 = vec(psi2[c])
        Threads.@threads for e in eachindex(p1)
            S[c, e] = Float32((D * p1[e] + D2 * c2 * p2[e]) / h)
            P[c, e] = Float32(pref * (p1[e] + 2D * c2 * p2[e]))
        end
    end
    return D, pref
end

if abspath(PROGRAM_FILE) == @__FILE__
    mode = ARGS[1]
    include(joinpath(@__DIR__, "common10.jl"))
    if mode == "check" || mode == "check512"      # N = 128 synthetic delta (or the real T4 512^3 delta) vs DiscoDJNative
        using DiscoDJNative
        const DJ = DiscoDJNative
        using Random
        if mode == "check"
            N = 128; L = 1.0
            Random.seed!(7)
            F = fft(randn(N, N, N))
            for k in 1:N, j in 1:N, i in 1:N
                q = sqrt(min(i - 1, N - i + 1)^2 + min(j - 1, N - j + 1)^2 + min(k - 1, N - k + 1)^2) / N
                F[i, j, k] *= q == 0 ? 0 : exp(-(q / 0.15)^2) / q^1.2
            end
            δ = real(ifft(F)); δ .*= 0.3 / std(δ)
        else        # real T4 delta (unfiltered, full Nyquist power), reference with the 3/2-rule
            L = 1.0
            δ = h5open(f -> read(f["delta"]), "/zpool/nvme/data/tabel_scratch/zoomlpt/wpL/delta_L1_N512.h5", "r"); N = size(δ, 1)
        end
        # reference: DiscoDJNative (as t4/lib.jl)
        fh = rfft(δ, [3, 1, 2]); kf(n) = [(i <= n ÷ 2 ? i : i - n) * 2π / L for i in 0:n-1]; kx = kf(N); kz = [i * 2π / L for i in 0:N÷2]
        for l in axes(fh, 3), j in axes(fh, 2), i in axes(fh, 1)
            k2 = kx[i]^2 + kx[j]^2 + kz[l]^2; fh[i, j, l] = k2 == 0 ? 0 : -fh[i, j, l] / k2
        end
        K = DJ.to_gpu(DJ.nlpt_kernels(N, L; T = Float32, ext = 3N ÷ 2))
        sh = DJ.compute_core(CuArray(ComplexF32.(fh)), K; n_order = 2, mode = :fast)
        r1 = reshape(Array(sh["psi_1"]), :, 3); r2 = reshape(Array(sh["psi_2"]), :, 3)
        eng = StreamFFT.Engine(Float32; path = mode == "check" ? :A : :auto)
        p1, p2 = psi_stream(eng, Float32.(δ), L)
        for c in 1:3
            m1 = vec(p1[c]); m2 = vec(p2[c])
            e1 = sqrt(sum(abs2, m1 .- r1[:, c]) / sum(abs2, r1[:, c]))
            local c2 = sum(m2 .* r2[:, c]) / sum(abs2, m2)
            e2 = sqrt(sum(abs2, c2 .* m2 .- r2[:, c]) / sum(abs2, r2[:, c]))
            @printf "comp %d: psi1 rel err %.3e;  psi2: best scale c2 = %.6f (-3/7 = %.6f), rel err after scaling %.3e\n" c e1 c2 3 / 7 e2
        end
    else                    # production
        N = NP; L = L_BOX; n = N^3
        dir = joinpath(WL, ICSUB); mkpath(dir)
        a0 = 1 / (1 + ZSTART_PM)
        t_load = @elapsed δ = h5open(f -> Float32.(read(f["delta"])), joinpath(WL, "delta_P10_N1024.h5"), "r")
        say(@sprintf("delta loaded (%.0f s), rms %.5f", t_load, sqrt(mean(abs2, δ))))
        eng = StreamFFT.Engine(Float32; path = Symbol(get(ENV, "SFFT_PATH", "auto")))
        t = @elapsed psi1, psi2 = psi_stream(eng, δ, L)
        say(@sprintf("psi1, psi2 via StreamFFT (path %s): %.0f s", StreamFFT.last_path(eng), t))
        δ = nothing; GC.gc()
        local c2 = parse(Float64, get(ENV, "C2", string(3 / 7)))
        S = Array{Float32}(undef, 3, n); P = Array{Float32}(undef, 3, n)
        D, pref = assemble_SP!(S, P, psi1, psi2, c2; N, L, a_start = a0, Omega_m = OMEGA_M)
        say(@sprintf("assembled; rms s = %.4f cells, max |s| = %.2f cells, rms p = %.4e", sqrt(mean(abs2, S)), maximum(abs, S), sqrt(mean(abs2, P))))
        write(joinpath(dir, "S.f32.tmp"), S); mv(joinpath(dir, "S.f32.tmp"), joinpath(dir, "S.f32"); force = true)
        write(joinpath(dir, "P.f32.tmp"), P); mv(joinpath(dir, "P.f32.tmp"), joinpath(dir, "P.f32"); force = true)
        open(joinpath(dir, "ics.toml"), "w") do io
            println(io, "N = $N\nL = $L\na_start = $a0\nz_start = $ZSTART_PM\nOmega_m = $OMEGA_M\nc2 = $c2\nD = $D\npref = $pref")
            println(io, "layout = \"S,P: raw Float32 [3, N^3] column-major; lattice e = i + N j + N^2 k (0-based); S = displacement from cell-centred lattice (i+1/2) in cells; P = a^2 dx/dt (H0=1)\"")
            println(io, "created = \"$(now())\"\nmethod = \"StreamFFT Mult(:grad/:tide); 2LPT source on N^3 grid (no 3/2 dealiasing)\"")
        end
        say("wrote ics")
    end
end
