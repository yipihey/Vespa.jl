# Part A (baryons): a MUSIC camb_file transfer table with PHYSICAL baryon columns, from the CLASS species tables of the P13 run (lin13.jl, the same tables the R7 species pipeline uses).
#   col 2  T_cdm = dc/k^2     col 3 T_b = db/k^2     col 7 T_tot = dm/k^2 (MUSIC normalises sigma_8 and uses it for delta_matter)
#   col 11 Tv_cdm = Gc cf/vfact/k^2     col 12 Tv_b = Gb cf/vfact/k^2     (Gx = -theta_x [1/Mpc]; cf = c/h; vfact = MUSIC's radiation-aware f a H / h at zstart, ZeroRadiation = false)
# so that MUSIC's  v = vfact * grad(u[Tv])  equals the CLASS velocity  cf * psi[G]  (1LPT) exactly: the velocity columns carry CLASS' radiation-aware growth rates per species,
# and no ZeroRadiation bias enters at 1st order (see the report: ratio Tv/T at k = 0.1 h/Mpc).  The table stops at kmax so that every column stays positive (Gb changes sign at 2.08e4 h/Mpc).
#   julia make_tf_bar.jl <out.txt> [kmax=1.2e4]
using ZoomLPT, Printf
include(joinpath(@__DIR__, "..", "..", "src", "m2g_cosmo.jl")); using .M2GCosmo
include(joinpath(@__DIR__, "..", "p13b", "lin13.jl"))
out = ARGS[1]; kmax = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 1.2e4
bg, lt = load_lin13(); a0 = 1 / 201.0; h = 0.67742; cf = 299792.458 / h
Or = omega_r_music(h=h, Tcmb=2.7255, N_ur=2.046)
cosmo = MusicCosmo(Omega_m=0.3099, Omega_L=0.6901, H0=67.742, Omega_r=Or)   # ZeroRadiation = false (Tom, 6 Dec)
vf, f = vfact_music(cosmo, 200.0)
vf0, f0 = vfact_music(MusicCosmo(Omega_m=0.3099, Omega_L=0.6901, H0=67.742), 200.0)
println("Omega_r ", Or, "  vfact(radiation) ", vf, " f ", f, " | vfact(ZeroRadiation) ", vf0, " f ", f0, " ratio ", vf/vf0)
kt = filter(<=(kmax), exp.(lt.lnk[:m]))
open(out, "w") do io
    println(io, "# P13 CLASS species at z=200, camb_file columns (T/k^2): d_cdm d_b d_tot ; v_cdm v_b = G cf/vfact (vfact = $vf) so that MUSIC's v = vfact grad u[Tv] = cf psi[G]")
    for k in kt
        dc = ZoomLPT.lin_T(lt, :c, k, a0); db = ZoomLPT.lin_T(lt, :b, k, a0); dm = ZoomLPT.lin_T(lt, :m, k, a0)
        gc = -ZoomLPT.lin_theta(lt, :c, k, a0) * cf / vf; gb = -ZoomLPT.lin_theta(lt, :b, k, a0) * cf / vf
        (dc > 0 && db > 0 && dm > 0 && gc > 0 && gb > 0) || error("non-positive column at k=$k")
        @printf(io, "%.12e %.12e %.12e 1 1 1 %.12e 1 1 1 %.12e %.12e 1\n", k, dc / k^2, db / k^2, dm / k^2, gc / k^2, gb / k^2)
    end
end
println("wrote ", out, " ", length(kt), " rows, k ", kt[1], " .. ", kt[end], " vfact ", vf)
for k in (1.05e-5, 1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0, 1000.0)
    Gc = -ZoomLPT.lin_theta(lt, :c, k, a0); Gb = -ZoomLPT.lin_theta(lt, :b, k, a0); Gm = -ZoomLPT.lin_theta(lt, :m, k, a0)
    @printf("k=%.2f: Tv/T (cdm, b, m) = %.5f %.5f %.5f  (Tv=cf G/vfact; the file columns are Tv_c/T_c ... ) Tvb/Tvc %.5f\n", k, cf * Gc / vf / ZoomLPT.lin_T(lt, :c, k, a0), cf * Gb / vf / ZoomLPT.lin_T(lt, :b, k, a0), cf * Gm / vf / ZoomLPT.lin_T(lt, :m, k, a0), Gb / Gc)
end
