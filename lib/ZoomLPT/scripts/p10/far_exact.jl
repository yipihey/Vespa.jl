# P10d: independent minimum-image cube sum of the net acceleration at the frame centre from ALL lattice elements with s > R_N (perturbed minus unperturbed lattice), 1024^3 elements,
# from the parent ICs (S.f32, unfiltered).  g_out(R_N); the far-zone estimate is g_out - g_shell_exact (shell_exact.jl).   usage: far_exact.jl <table.h5>
using ZoomLPT, Printf, Mmap
include(joinpath(@__DIR__, "common10.jl"))
tab = ZoomLPT.read_table(ARGS[1]); qc = tab.q_c; RN = tab.R_N
a0 = 1 / (1 + ZSTART_PM); D = ZoomLPT.growth_D(a0; Ωm = OMEGA_M)
al, xc, d1, d2 = ZoomLPT.table_eval(tab, D); dq = xc .- qc
S = Mmap.mmap(joinpath(WL, ICSUB, "S.f32"), Matrix{Float32}, (3, NP^3))
function fsum(S, qc, dq, RN, L, N, h)
    nth = Threads.nthreads(); part = zeros(3, nth); V = h^3
    Threads.@threads :static for t in 1:nth
        k0 = (t - 1) * cld(N, nth); k1 = min(N - 1, t * cld(N, nth) - 1)
        for k in k0:k1, j in 0:N-1, i in 0:N-1
            e = i + 1 + N * j + N^2 * k
            q1 = (i + 0.5) * h - qc[1]; q2 = (j + 0.5) * h - qc[2]; q3 = (k + 0.5) * h - qc[3]
            q1 -= L * round(q1 / L); q2 -= L * round(q2 / L); q3 -= L * round(q3 / L)
            if q1 * q1 + q2 * q2 + q3 * q3 > RN * RN
                x1 = q1 + Float64(S[1, e]) * h - dq[1]; x2 = q2 + Float64(S[2, e]) * h - dq[2]; x3 = q3 + Float64(S[3, e]) * h - dq[3]
                # nearest periodic image of the displaced element relative to the frame centre
                x1 -= L * round(x1 / L); x2 -= L * round(x2 / L); x3 -= L * round(x3 / L)
                r3 = (x1 * x1 + x2 * x2 + x3 * x3)^1.5
                w = V / (4π * r3)
                part[1, t] += w * x1; part[2, t] += w * x2; part[3, t] += w * x3
                r3l = (q1 * q1 + q2 * q2 + q3 * q3)^1.5; wl = V / (4π * r3l)           # unperturbed lattice
                part[1, t] -= wl * q1; part[2, t] -= wl * q2; part[3, t] -= wl * q3
            end
        end
    end
    return vec(sum(part; dims = 2))
end
t = @elapsed g = fsum(S, qc, dq, RN, L_BOX, NP, H_MESH)
@printf "g_out_cube (s > R_N=%.1f cells, perturbed - lattice, min-image cube): %s  (%.0f s)\n" RN / H_MESH string(round.(g, sigdigits = 4)) t
