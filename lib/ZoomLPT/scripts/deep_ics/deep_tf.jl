# High-k CDM transfer function with WIMP kinetic-decoupling + free-streaming cutoff, for MUSIC2 `camb_file`.
#
# Route (see docs/zoomlpt/reports/P1_deep_ics.md):
#   T(k) = T_CLASS(k)                      k <= k_J   (CLASS at z_start, shape normalised to 1 at k->0)
#        = k^-2 (a + A ln k)               k >  k_J   (Meszaros log growth, matched in value and slope at k_J)
#   times D(k) = [1 - 2/3 (k/kfs)^2] exp[-(k/kfs)^2 - (k/kd)^2]       (Green, Hofmann & Schwarz 2005, eq. 47)
#   kd  = 3.76e7 /Mpc (m/100GeV)^1/2 (Tkd/30MeV)^1/2                   (eq. 30)
#   kfs = 1.70e6 /Mpc (m/100GeV)^1/2 (Tkd/30MeV)^1/2 / (1+ln(Tkd/30MeV)/19.2)   (eq. 43)
# The polynomial factor changes sign at k = sqrt(3/2) kfs (GHS: valid for k < kfs); we tabulate |D| so
# that P(k) = T^2 is exactly the paper's; the phase flip of the (already e^-1.5-suppressed) modes beyond is lost.
# EH no-wiggle fallback / cross-check: Eisenstein & Hu 1999 (ApJ 511, 5) eqs. 29-31.

using Printf

"EH99 zero-baryon-wiggle transfer function; k in h/Mpc."
function eh_nowiggle(k; Om=0.3099, Ob=0.0489, h=0.677, Tcmb=2.7255)
    Θ = Tcmb / 2.7; ωm = Om * h^2; ωb = Ob * h^2; fb = ωb / ωm
    s = 44.5 * log(9.83 / ωm) / sqrt(1 + 10 * ωb^0.75)            # Mpc
    αΓ = 1 - 0.328 * log(431 * ωm) * fb + 0.38 * log(22.3 * ωm) * fb^2
    kMpc = k * h
    Γ = Om * h * (αΓ + (1 - αΓ) / (1 + (0.43 * kMpc * s)^4))
    q = k * Θ^2 / Γ
    L0 = log(2ℯ + 1.8q); C0 = 14.2 + 731 / (1 + 62.5q)
    return L0 / (L0 + C0 * q^2)
end

"Read a CLASS `*_tk.dat` file -> (k[h/Mpc], T_cdm normalised to 1 at lowest k, T_b)."
function read_class_tk(path)
    rows = Vector{Vector{Float64}}()
    for l in eachline(path)
        (isempty(strip(l)) || startswith(l, "#")) && continue
        push!(rows, parse.(Float64, split(l)))
    end
    k = [r[1] for r in rows]; dc = [r[4] for r in rows]; db = [r[3] for r in rows]
    Tc = abs.(dc) ./ k .^ 2; Tb = abs.(db) ./ k .^ 2
    n0 = Tc[1]
    return k, Tc ./ n0, Tb ./ n0
end

"Damping/free-streaming comoving wavenumbers in h/Mpc (GHS05 eqs 30,43; omega_m=0.14 baked into the fit)."
function wimp_scales(; m_GeV=100.0, Tkd_MeV=30.0, h=0.677)
    f = sqrt(m_GeV / 100) * sqrt(Tkd_MeV / 30)
    kd = 3.76e7 * f                                   # 1/Mpc
    kfs = 1.70e6 * f / (1 + log(Tkd_MeV / 30) / 19.2) # 1/Mpc
    return (kd=kd / h, kfs=kfs / h, kd_Mpc=kd, kfs_Mpc=kfs)
end

"Cutoff mass: matter mass in a sphere of radius pi/k_fs [Msun]."
function wimp_Mcut(; m_GeV=100.0, Tkd_MeV=30.0, Om=0.3099, h=0.677)
    s = wimp_scales(; m_GeV, Tkd_MeV, h)
    ρ = 2.775e11 * h^2 * Om                           # Msun/Mpc^3 (physical-comoving, h-free)
    return 4π / 3 * (π / s.kfs_Mpc)^3 * ρ
end

"GHS05 eq. 47 amplitude damping, signed."
function wimp_damping(k; m_GeV=100.0, Tkd_MeV=30.0, h=0.677)
    s = wimp_scales(; m_GeV, Tkd_MeV, h)
    return (1 - 2 / 3 * (k / s.kfs)^2) * exp(-(k / s.kfs)^2 - (k / s.kd)^2)
end

"Log-extended CDM transfer function: CLASS up to kJ, then k^2 T = a + A ln k matched in value and slope."
function extend_log(k, T; kJ=nothing, fitwin=2.0)
    kJ === nothing && (kJ = k[end])
    i = findlast(<=(kJ), k)
    sel = findall(x -> kJ / fitwin <= x <= kJ, k)
    y = T .* k .^ 2; lk = log.(k)
    # least-squares line y = a + A lk over the window
    X = [ones(length(sel)) lk[sel]]; c = X \ y[sel]
    A = c[2]
    a = y[i] - A * lk[i]                              # force exact continuity at kJ
    f(kk) = kk <= k[i] ? exp(_interp(log.(k[1:i]), log.(T[1:i]), log(kk))) : (a + A * log(kk)) / kk^2
    return f, (kJ=k[i], A=A, a=a)
end

function _interp(x, y, xq)
    xq <= x[1] && return y[1]
    j = searchsortedlast(x, xq); j >= length(x) && return y[end]
    t = (xq - x[j]) / (x[j+1] - x[j]); return y[j] * (1 - t) + y[j+1] * t
end

"""
    build_wimp_transfer(class_tk; kJ, m_GeV, Tkd_MeV, kmin, kmax, nperdec, h, Om, cutoff=true)
Return (k, T). `class_tk` is a CLASS `*_tk.dat` path (output = mTk).
"""
function build_wimp_transfer(class_tk; kJ=nothing, m_GeV=100.0, Tkd_MeV=30.0, kmin=1e-4, kmax=1e11,
                             nperdec=40, h=0.677, Om=0.3099, cutoff=true)
    if class_tk === nothing          # EH99 no-wiggle fallback (its ln(e+1.8q)/q^2 tail is the Meszaros log; ~4% off CLASS at z=100)
        f = kk -> eh_nowiggle(kk; Om, h); info = (kJ=NaN, A=NaN, a=NaN)
    else
        k0, T0, _ = read_class_tk(class_tk)
        f, info = extend_log(k0, T0; kJ)
    end
    nd = round(Int, log10(kmax / kmin) * nperdec)
    k = exp10.(range(log10(kmin), log10(kmax), length=nd + 1))
    T = [f(kk) for kk in k]
    if cutoff
        D = [abs(wimp_damping(kk; m_GeV, Tkd_MeV, h)) for kk in k]
        T = T .* D
    end
    return k, T, info
end

"""
Write MUSIC2 `camb_file` (13 columns, T0_music_fields.md convention): 1 k, 2 T_cdm, 3 T_b, 7 T_tot,
11 T_v,cdm, 12 T_v,b carry the same T; 4-6, 8-10, 13 are unused fillers. All entries > 0 (log10 taken):
floor 1e-30 * max(T).
"""
function write_camb_file(path, k, T)
    Tf = max.(T, 1e-30 * maximum(T))
    open(path, "w") do io
        println(io, "# k[h/Mpc] T_cdm T_b - - - T_tot - - - T_vcdm T_vb -   (camb_file layout; written by deep_tf.jl)")
        for (kk, t) in zip(k, Tf)
            @printf(io, "%.10e %.10e %.10e %.3e %.3e %.3e %.10e %.3e %.3e %.3e %.10e %.10e %.3e\n",
                    kk, t, t, 1.0, 1.0, 1.0, t, 1.0, 1.0, 1.0, t, t, 1.0)
        end
    end
    return path
end
