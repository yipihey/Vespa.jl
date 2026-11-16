# P14 part A: analytic decomposition of the frame/table identity from the stored table (no mesh).
#   acc_frame(a) = (a^2 E/(1.5 Om)) d p_f/da  (physical acceleration of the frame, p_f = E a^3 sum_o dW_o/da m_o)
#   ext1(D)      = -grad of the table's l = 1 interior potential (about x_c)
#   shell(D)     = direct sum of the zone-S shell (weights V W), perturbed minus unperturbed (lattice hole), at the expansion centre
# usage: julia --project=../p10 ident14.jl <table.h5> [n_D]
using ZoomLPT, HDF5, LinearAlgebra, Printf, Statistics
const ZL = ZoomLPT
tab = ZL.read_table(ARGS[1]); nD = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 12
LT = ZL.LawTime(tab.growth); Om = LT.bg.Ωc + LT.bg.Ωb
mpsi = reshape(Float64.(tab.criterion["mean_psi"]), 3, :)
no = size(mpsi, 2); println("orders in the frame: ", no, " ; table D = [", tab.D[1], ", ", tab.D[end], "] ; Omega_src ", Om)
pf(a) = (D = ZL.lt_D(LT, a); dw = ZL.lt_dWda(LT, D); ZL.lt_E(LT, a) * a^3 .* [sum(dw[o] * mpsi[c, o] for o in 1:no) for c in 1:3])
function accf(a; rel = 1e-4)
    ε = rel * a; alo = max(a - ε, LT.a[1]); ahi = min(a + ε, LT.a[end])
    (a^2 * ZL.lt_E(LT, a) / (1.5 * Om)) .* ((pf(ahi) .- pf(alo)) ./ (ahi - alo))
end
sh = tab.shell; qr = ZL.shell_qrel(tab); psi = ZL.shell_psi_rel(tab); nS = length(sh.V)
s = vec(sqrt.(sum(abs2, qr; dims = 1))); W = [ZL.taper_weight(s[j]; R = tab.R_S, t = tab.taper_t) for j in 1:nS]; vw = sh.V .* W
K(x, y, z) = (r3 = (x^2 + y^2 + z^2)^1.5; (x / r3, y / r3, z / r3) ./ (4π))
function shellforce(D)
    w = ZL.lt_weights(LT, D); g = zeros(3)
    for j in 1:nS
        x = qr[1, j]; y = qr[2, j]; z = qr[3, j]
        for o in 1:length(psi); x += w[o] * psi[o][1, j]; y += w[o] * psi[o][2, j]; z += w[o] * psi[o][3, j]; end
        k1 = K(x, y, z); k0 = K(qr[1, j], qr[2, j], qr[3, j]); g .+= vw[j] .* (collect(k1) .- collect(k0))
    end
    return g
end
Ds = range(tab.D[1] * 1.02, tab.D[end] * 0.98; length = nD)
@printf("%9s %8s | %-34s | %-34s | %-34s | %9s\n", "D", "z", "acc_frame (x,y,z)", "ext l=1 (x,y,z)", "shell net (x,y,z)", "|res|/|acc|")
for D in Ds
    a = ZL.lt_a(LT, D); af = accf(a); al = ZL.table_eval(tab, D)[1]; e1 = -[al[4], al[2], al[3]]; gs = shellforce(D)
    res = e1 .+ gs .- af
    @printf("%9.5f %8.2f | %10.3e %10.3e %10.3e | %10.3e %10.3e %10.3e | %10.3e %10.3e %10.3e | %9.3e   res=(%9.2e %9.2e %9.2e)\n", D, 1 / a - 1, af..., e1..., gs..., norm(res) / norm(af), res...)
end
