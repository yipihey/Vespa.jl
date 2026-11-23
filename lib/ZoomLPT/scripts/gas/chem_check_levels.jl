# Per-level chem freeze check through the EXACT BlockAMR codec path (CPU).  Real run dt: root (L0)
# dt = 2^9 x 1.08e-5 code = 5.5e-3 x a^2/H0 = 0.36 Myr, strict 2:1 subcycling, chemk = 1 (one chem call per
# level-substep, 2^l calls/root step).  Core cell: n_H 0.65, T 2300 K, x_e 3.35e-4, x_H2(mass) 1.8e-5, z 15.
# usage: julia --project=lib/BlockAMR/test lib/ZoomLPT/scripts/gas/chem_check_levels.jl
using BlockAMR, Printf
import ChemistryKernels; const CKm = ChemistryKernels
MH = 1.6726e-24; KB = 1.380649e-16; FH = 0.76; GAM = 5/3; z = 15.0; nH = 0.65; T0 = 2300.0; xe = 3.35e-4; xh2 = 1.8e-5
rho = nH*MH/FH; eint = KB*T0/((GAM-1)*1.22*MH)
tu = 1.0; a = 1/(1+z); H0 = 67.66e5/3.0857e24; t_unit_s = a^2/H0      # code time unit [s] (gas_units)
dt_code(l) = 1.08e-5 * 2.0^(9-l)
tcode = 1.0e-12                                                       # chem called with dt in "code" -> pass seconds via time_units
function run_mode(mode, dts, ncall)
    hier = AMRHierarchy(; nbase=(8,8,8), B=8, backend=:cpu, T=Float32, nsp=3, gamma=GAM)
    lev = init_base_level!(hier); build_level_tables!(hier, 0); n = lev.cap*lev.stride
    hD = zeros(n); hG = zeros(n); hz = zeros(n)
    for s in lev.live, c in ((Int(s)-1)*lev.stride+1):((Int(s)-1)*lev.stride+lev.nd^3); hD[c] = 1.0; hG[c] = eint; end
    BlockAMR.encode_from_host!(lev, hD, hz, hz, hz, hG, hG)
    copyto!(lev.sp[1], fill(CKm.encode_log2sp(Float32(xe*FH)), n)); copyto!(lev.sp[2], fill(CKm.encode_log2sp(Float32(xh2)), n)); copyto!(lev.sp[3], fill(CKm.encode_log2sp(1.0f-9), n))
    for _ in 1:ncall
        chem_level!(hier, 0, dts; a_value=a, density_units=rho, length_units=1.0, time_units=1.0, hubble=67.66, Om=0.3085, OL=0.6915, fh=FH, mode=mode)
    end
    s = lev.live[1]; idx = (Int(s)-1)*lev.stride + (lev.ng*lev.nd+lev.ng)*lev.nd + lev.ng + 1
    sprn = maximum(abs, Array(lev.spr[2]))
    (CKm.decode_log2sp(Float64, Array(lev.sp[1])[idx])/FH, CKm.decode_log2sp(Float64, Array(lev.sp[2])[idx]), sprn)
end
Myr = 3.15576e13
@printf("code time unit a^2/H0 = %.3e s = %.2f Myr; root dt = %.3f Myr\n", t_unit_s, t_unit_s/Myr, dt_code(0)*t_unit_s/Myr)
@printf("%3s %10s %9s %7s | %-22s | %-22s | %-22s\n", "L", "dt[code]", "dt[yr]", "calls", "u16 x_e / x_H2", "f32+sigmaDelta", "f64 ref")
tot = 1.0*Myr                                                         # integrate 1 Myr at every level's own dt
for l in (0, 3, 6, 8, 9)
    dts = dt_code(l)*t_unit_s; nc = round(Int, tot/dts)
    u = run_mode(:full_u16, dts, nc); f = run_mode(:full_f32, dts, nc)
    r=[rho]; e=[eint]; h=[xe*FH*rho]; m=[xh2*rho]; d=[1e-9*rho]
    for _ in 1:nc; CKm.solve_chem!(r,e,h,m,d; a_value=a, dt=dts, density_units=1.0, length_units=1.0, time_units=1.0, hubble=67.66, Om=0.3085, OL=0.6915, fh=FH, deuterium=true, precision=Float64); end
    @printf("%3d %10.3e %9.0f %7d | %.4e %.4e | %.4e %.4e | %.4e %.4e   (|spr| %.1e)\n", l, dt_code(l), dts/3.156e7, nc, u[1], u[2], f[1], f[2], h[1]/rho/FH, m[1]/rho, f[3])
end
