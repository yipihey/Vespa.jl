# P10d: force at the frame centre from the 26 nearest periodic IMAGES of the zone N (weight 1, unfiltered parent ICs) and shell S (table weights) -- perturbed minus unperturbed lattice.
# These images are part of the periodic parent but absent from the isolated hybrid (the table's F-zone Ewald sum has no images of the excluded ball).   usage: images_NS.jl <table.h5>
using ZoomLPT, Printf, Mmap
include(joinpath(@__DIR__, "common10.jl"))
tab = ZoomLPT.read_table(ARGS[1]); qc = tab.q_c; RN = tab.R_N; sh = tab.shell
a0 = 1 / (1 + ZSTART_PM); D = ZoomLPT.growth_D(a0; Ωm = OMEGA_M)
al, xc, d1, d2 = ZoomLPT.table_eval(tab, D); dq = xc .- qc
S = Mmap.mmap(joinpath(WL, ICSUB, "S.f32"), Matrix{Float32}, (3, NP^3))
L = L_BOX; h = H_MESH; N = NP
function build_lists(S, qc, dq, RN, L, N, h)
    ids = Int[]
    m = ceil(Int, RN / h) + 2; c0 = ntuple(c -> floor(Int, qc[c] / h), 3)
    for dk in -m:m, dj in -m:m, di in -m:m
        I, J, K = c0[1] + di, c0[2] + dj, c0[3] + dk
        q1 = (I + 0.5) * h - qc[1]; q2 = (J + 0.5) * h - qc[2]; q3 = (K + 0.5) * h - qc[3]
        q1 * q1 + q2 * q2 + q3 * q3 < RN * RN || continue
        push!(ids, mod(I, N) + 1 + N * mod(J, N) + N^2 * mod(K, N))
    end
    n = length(ids); Q = Matrix{Float64}(undef, 3, n); X = similar(Q)
    for (a, e) in enumerate(ids)
        i = (e - 1) % N; j = ((e - 1) ÷ N) % N; k = (e - 1) ÷ N^2
        q = ((i + 0.5) * h - qc[1], (j + 0.5) * h - qc[2], (k + 0.5) * h - qc[3])
        for c in 1:3
            qq = q[c] - L * round(q[c] / L); Q[c, a] = qq; X[c, a] = qq + Float64(S[c, e]) * h - dq[c]
        end
    end
    return Q, X
end
function sumimg(Q, X, w, sh)
    nth = Threads.nthreads(); n = size(Q, 2); part = zeros(3, nth)
    Threads.@threads :static for t in 1:nth
        for a in (1 + (t - 1) * cld(n, nth)):min(n, t * cld(n, nth))
            @inbounds begin
                x1 = X[1, a] + sh[1]; x2 = X[2, a] + sh[2]; x3 = X[3, a] + sh[3]
                l1 = Q[1, a] + sh[1]; l2 = Q[2, a] + sh[2]; l3 = Q[3, a] + sh[3]
                r3 = (x1 * x1 + x2 * x2 + x3 * x3)^1.5; r3l = (l1 * l1 + l2 * l2 + l3 * l3)^1.5; ww = w[a] / (4π)
                part[1, t] += ww * (x1 / r3 - l1 / r3l); part[2, t] += ww * (x2 / r3 - l2 / r3l); part[3, t] += ww * (x3 / r3 - l3 / r3l)
            end
        end
    end
    return vec(sum(part; dims = 2))
end
QN, XN = build_lists(S, qc, dq, RN, L, N, h); wN = fill(h^3, size(QN, 2))
QS = Matrix{Float64}(undef, 3, length(sh.V)); XS = similar(QS)
for a in eachindex(sh.V), c in 1:3
    QS[c, a] = sh.q[c, a] - qc[c]; XS[c, a] = QS[c, a] + D * sh.psi1[c, a] + D^2 * sh.psi2[c, a] - dq[c]
end
function img_force(nshift)
    sh_ = (nshift[1] * L, nshift[2] * L, nshift[3] * L)
    return sumimg(QN, XN, wN, sh_) .+ sumimg(QS, XS, sh.V, sh_)
end
gtot = zeros(3)
for nz in -1:1, ny in -1:1, nx in -1:1
    (nx, ny, nz) == (0, 0, 0) && continue
    gtot .+= img_force((nx, ny, nz))
end
@printf "R_N = %.1f cells (R_S/L = %.3f): force at the centre from the 26 nearest images of N+S (perturbed - lattice): %s\n" RN / h tab.R_S / L string(round.(gtot, sigdigits = 4))
