# P10d: exact (direct-sum) net acceleration at the target centre from the table's zone-S elements, perturbed minus unperturbed lattice, at D(a_start):
#   g = sum_s w_s [ xr_s / (4 pi |xr_s|^3) ]   (a = -grad phi, lap phi = rho in mean-density units; w_s = V W_S in (h^-1 Mpc)^3, xr = element position relative to x_c)
# usage: julia -t 16 --project=lib/ZoomLPT/scripts/p10 shell_exact.jl <table.h5>
using ZoomLPT, Printf, LinearAlgebra
include(joinpath(@__DIR__, "common10.jl"))
tab = ZoomLPT.read_table(ARGS[1]); sh = tab.shell
a0 = 1 / (1 + ZSTART_PM); D = ZoomLPT.growth_D(a0; Ωm = OMEGA_M)
al, xc, d1, d2 = ZoomLPT.table_eval(tab, D)          # frame centre x_c(D) (absolute), expansion about q_c
qc = tab.q_c; n = length(sh.V)
dq = xc .- qc                                        # frame displacement
function fsum(pert::Bool)
    nth = Threads.nthreads(); part = zeros(3, nth)
    Threads.@threads :static for t in 1:nth
        lo = 1 + (t - 1) * cld(n, nth); hi = min(n, t * cld(n, nth))
        for j in lo:hi
            x = sh.q[1, j] - qc[1]; y = sh.q[2, j] - qc[2]; z = sh.q[3, j] - qc[3]
            if pert
                x += D * sh.psi1[1, j] + D^2 * sh.psi2[1, j] - dq[1]; y += D * sh.psi1[2, j] + D^2 * sh.psi2[2, j] - dq[2]; z += D * sh.psi1[3, j] + D^2 * sh.psi2[3, j] - dq[3]
                for (k, P) in enumerate(sh.psi_higher); p = D^(k + 2); x += p * P[1, j]; y += p * P[2, j]; z += p * P[3, j]; end
            end
            # periodic images beyond the box are not summed: the zone-S shell lies inside the sphere R_S + t/2 << L/2
            r3 = (x * x + y * y + z * z)^1.5
            w = sh.V[j] / (4π * r3)
            part[1, t] += w * x; part[2, t] += w * y; part[3, t] += w * z
        end
    end
    return vec(sum(part; dims = 2))
end
gp = fsum(true); gl = fsum(false)
@printf "shell elements %d, R_N = %.1f cells, R_S = %.1f cells, D = %.6f\n" n tab.R_N / H_MESH tab.R_S / H_MESH D
@printf "EXACT shell net g (perturbed)   = %s\n" string(round.(gp, sigdigits = 4))
@printf "EXACT shell net g (lattice)     = %s\n" string(round.(gl, sigdigits = 4))
@printf "EXACT perturbed - lattice       = %s\n" string(round.(gp .- gl, sigdigits = 4))
@printf "table l=1 (y,z,x) = %s ; frame d2 etc: x_c - q_c = %s\n" string(round.(al[2:4], sigdigits = 4)) string(round.(dq, sigdigits = 4))
