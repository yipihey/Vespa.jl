# Exact solution of the Euler Riemann problem with a different ideal-gas gamma on each side of the initial
# discontinuity (Toro, Riemann Solvers, ch. 4, with side-specific gamma in f_K, A_K, B_K and the wave formulas).
# This is the exact solution of the variable-gamma Sod problem when gamma is carried by the fluid (a contact-
# attached label), which is what the per-cell gamma(x_H2, T) hydro does.
struct RP2g; ρL; uL; pL; γL; ρR; uR; pR; γR; ps; us; end

function _fK(p, ρK, pK, γK)
    if p > pK
        A = 2 / ((γK + 1) * ρK); B = (γK - 1) / (γK + 1) * pK
        return (p - pK) * sqrt(A / (p + B))
    else
        c = sqrt(γK * pK / ρK)
        return 2c / (γK - 1) * ((p / pK)^((γK - 1) / (2γK)) - 1)
    end
end
function _dfK(p, ρK, pK, γK)
    if p > pK
        A = 2 / ((γK + 1) * ρK); B = (γK - 1) / (γK + 1) * pK
        return sqrt(A / (B + p)) * (1 - (p - pK) / (2 * (B + p)))
    else
        c = sqrt(γK * pK / ρK)
        return 1 / (ρK * c) * (p / pK)^(-(γK + 1) / (2γK))
    end
end
function rp2g(ρL, uL, pL, γL, ρR, uR, pR, γR)
    f(p) = _fK(p, ρL, pL, γL) + _fK(p, ρR, pR, γR) + (uR - uL)
    p = 0.5 * (pL + pR)
    for _ in 1:100
        dp = f(p) / (_dfK(p, ρL, pL, γL) + _dfK(p, ρR, pR, γR))
        pn = max(p - dp, 1e-12 * min(pL, pR)); abs(pn - p) < 1e-14 * p && (p = pn; break); p = pn
    end
    us = 0.5 * (uL + uR) + 0.5 * (_fK(p, ρR, pR, γR) - _fK(p, ρL, pL, γL))
    return RP2g(ρL, uL, pL, γL, ρR, uR, pR, γR, p, us)
end
"(ρ, u, p, γ) at similarity coordinate s = (x - x0)/t."
function sample(r::RP2g, s)
    if s <= r.us            # left of the contact
        ρK, uK, pK, γK = r.ρL, r.uL, r.pL, r.γL
        if r.ps > pK        # left shock
            q = r.ps / pK; g = (γK - 1) / (γK + 1)
            SL = uK - sqrt(γK * pK / ρK) * sqrt((γK + 1) / (2γK) * q + (γK - 1) / (2γK))
            s < SL && return (ρK, uK, pK, γK)
            return (ρK * (q + g) / (g * q + 1), r.us, r.ps, γK)
        else                # left rarefaction
            cK = sqrt(γK * pK / ρK); cs = cK * (r.ps / pK)^((γK - 1) / (2γK))
            SH = uK - cK; ST = r.us - cs
            s < SH && return (ρK, uK, pK, γK)
            s > ST && return (ρK * (r.ps / pK)^(1 / γK), r.us, r.ps, γK)
            u = 2 / (γK + 1) * (cK + (γK - 1) / 2 * uK + s)
            c = 2 / (γK + 1) * (cK + (γK - 1) / 2 * (uK - s))
            return (ρK * (c / cK)^(2 / (γK - 1)), u, pK * (c / cK)^(2γK / (γK - 1)), γK)
        end
    else                    # right of the contact
        ρK, uK, pK, γK = r.ρR, r.uR, r.pR, r.γR
        if r.ps > pK
            q = r.ps / pK; g = (γK - 1) / (γK + 1)
            SR = uK + sqrt(γK * pK / ρK) * sqrt((γK + 1) / (2γK) * q + (γK - 1) / (2γK))
            s > SR && return (ρK, uK, pK, γK)
            return (ρK * (q + g) / (g * q + 1), r.us, r.ps, γK)
        else
            cK = sqrt(γK * pK / ρK); cs = cK * (r.ps / pK)^((γK - 1) / (2γK))
            SH = uK + cK; ST = r.us + cs
            s > SH && return (ρK, uK, pK, γK)
            s < ST && return (ρK * (r.ps / pK)^(1 / γK), r.us, r.ps, γK)
            u = 2 / (γK + 1) * (-cK + (γK - 1) / 2 * uK + s)
            c = 2 / (γK + 1) * (cK - (γK - 1) / 2 * (uK - s))
            return (ρK * (c / cK)^(2 / (γK - 1)), u, pK * (c / cK)^(2γK / (γK - 1)), γK)
        end
    end
end
