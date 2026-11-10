# Tabulated transfer function  T(k)·W(k)  for MUSIC2's `camb_file` plugin.
#
# Plugin/column convention (src/plugins/transfer_camb.cc, `read_table`): whitespace columns
#   1:k[h/Mpc] 2:T_cdm 3:T_baryon 4:photon 5:nu 6:mass_nu 7:T_total 8:no_nu 9:total_de 10:Weyl
#   11:T_v_cdm 12:T_v_baryon 13:v_b-v_cdm        (lines containing '#' are skipped)
# DM-only 1LPT reads col 7 (delta_matter); 2LPT reads the VELOCITY transfer function theta_matter
# = ((Om-Ob) col11 + Ob col12)/Om  (!).  We therefore write the SAME T·W in cols 2,3,7,11,12 so that the
# 1LPT and 2LPT runs see identical linear fields.  (The `music` plugin has no theta_matter: it throws
# "Invalid type requested" on any 2LPT run -> unusable here.)  Unused columns are 1.0 (never read;
# column 13 is read but unused).  All entries must be > 0 (log10 is taken): W is clamped at 1e-30.
# The table T is Eisenstein-Hu as evaluated by MUSIC itself (input_powerspec.txt of any `transfer = eisenstein`
# run: P = T² k^n_s * pnorm → T ∝ sqrt(P/k^n_s)), re-sampled on a 1.5 % log grid so that W is well resolved.
using Printf

function read_music_T(powerspec_file; nspec)
    k = Float64[]; T = Float64[]
    for ln in eachline(powerspec_file)
        startswith(ln, "#") && continue
        v = parse.(Float64, split(ln))
        push!(k, v[1]); push!(T, sqrt(v[4] / v[1]^nspec))
    end
    return k, T
end

# natural cubic Hermite (PCHIP-free) log-log interpolation: use simple cubic Catmull-Rom on (ln k, ln T)
function loglog_interp(k, T, kq)
    x = log.(k); y = log.(T); out = similar(kq)
    for (i, kk) in enumerate(kq)
        xq = log(kk); j = clamp(searchsortedlast(x, xq), 2, length(x) - 2)
        t = (xq - x[j]) / (x[j+1] - x[j])
        m1 = (y[j+1] - y[j-1]) / (x[j+1] - x[j-1]) * (x[j+1] - x[j])
        m2 = (y[j+2] - y[j]) / (x[j+2] - x[j]) * (x[j+1] - x[j])
        h00 = 2t^3 - 3t^2 + 1; h10 = t^3 - 2t^2 + t; h01 = -2t^3 + 3t^2; h11 = t^3 - t^2
        out[i] = exp(h00 * y[j] + h10 * m1 + h01 * y[j+1] + h11 * m2)
    end
    out
end

supergauss(k, kc, n) = exp(-(k / kc)^n)

"""write_tf_table(path, k, T; W=k->1) — camb_file format, all density/velocity columns = T·W."""
function write_tf_table(path, k, T; W=(k -> 1.0))
    open(path, "w") do io
        println(io, "# k T_cdm T_b photon nu mass_nu T_tot no_nu total_de Weyl Tv_cdm Tv_b vb-vc   (T x W, WP-C filtertable.jl)")
        for (kk, tt) in zip(k, T)
            v = max(tt * W(kk), 1e-30 * tt)
            @printf(io, "%.12e %.12e %.12e 1 1 1 %.12e 1 1 1 %.12e %.12e 1\n", kk, v, v, v, v, v)
        end
    end
end

"""σ8-type integral I[T,W] = ∫ dlnk k^{3+n_s} T² W² |3 j1(kR)/(kR)|²  (R = 8 Mpc/h), trapezoid in ln k."""
function sigma8_integral(k, T, W; nspec, R=8.0)
    f = map(zip(k, T)) do (kk, tt)
        x = kk * R; w8 = x < 1e-3 ? 1.0 : 3 * (sin(x) - x * cos(x)) / x^3
        kk^(3 + nspec) * (tt * W(kk))^2 * w8^2
    end
    lk = log.(k)
    sum((f[i] + f[i+1]) / 2 * (lk[i+1] - lk[i]) for i in 1:length(k)-1)
end
