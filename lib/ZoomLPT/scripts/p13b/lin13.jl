# P13b: radiation-aware linear tables of THIS universe (CLASS run `class/run_p13.ini`, same parameters MUSIC passes to its CLASS engine) and the ALL-MATTER growth law.
using ZoomLPT, Printf
const CD13 = get(ENV, "VESPA_CLASS_DIR", "/zpool/nvme/data/tabel_scratch/deepzoom/p13b/class")      # tables: music repo, examples/vespa_p13/class (unpack.sh)
const OMC13 = 0.259605; const OMB13 = 0.0488911        # CLASS Omega_cdm, Omega_b (MUSIC's input_class_parameters.ini)
function load_lin13(; zmax=200.5)
    bg = LinBackground(joinpath(CD13, "p13_background.dat"); Ωc=OMC13, Ωb=OMB13)
    lt = LinTransfer(CD13, "p13_", bg; kmax_ext=1.0, h=0.67742, zmax)            # kmax_ext = 1 < kmax_CLASS: no Meszaros extension (all-matter law is CLASS-only)
    return bg, lt
end
"""
    ode_law_all(lt; kband, arange, nodes, scale) -> GrowthLaw

The `ode_law` of ZoomLPT for the ALL-MATTER source (P13: DM-only run in which all matter clusters): sub-horizon one-fluid growth
δ'' + (2 + dlnE/dlna) δ' = 1.5 (Ω_c+Ω_b) a⁻³E⁻² δ on CLASS' radiation-aware E(a), started from CLASS' δ_m and dδ_m/dlna (θ_m-based) at a0; rank 2 exactly
(c1 = G1, B1 = 1, c2 = G2, B2 = f0(k)).  Same construction as `ZoomLPT.ode_law(lt, :c)` (which is smooth-baryon only); no library change.
`err` = max relative difference of the ODE solution to CLASS' own δ_m(k, a) on the table nodes (physics: baryon pressure, CLASS two-fluid).
"""
function ode_law_all(lt::LinTransfer; kband=(1e-3, 1e4), arange=(exp(lt.lna[1]), 1.0), nodes::Int=0, floor::Real=0.02, scale::Real=1.0, nper::Int=40)
    sp = :m; ZL = ZoomLPT
    ia = findall(l -> exp(l) >= arange[1] * (1 - 1e-9) && exp(l) <= arange[2] * (1 + 1e-9), lt.lna)
    lk = lt.lnk[sp]; ik = findall(l -> exp(l) >= kband[1] * (1 - 1e-9) && exp(l) <= kband[2] * (1 + 1e-9), lk)
    isempty(ia) && error("no a nodes"); isempty(ik) && error("no k nodes in band")
    lnas = nodes > 0 ? collect(range(lt.lna[ia[1]], lt.lna[ia[end]]; length=nodes)) : lt.lna[ia]
    bg = lt.bg; Ωs = bg.Ωc + bg.Ωb
    G1, dG1 = ZL.growth_ode(bg, Ωs, lnas, 1.0, 0.0; nper); G2, dG2 = ZL.growth_ode(bg, Ωs, lnas, 0.0, 1.0; nper)
    M0 = lt.δ[sp][ik, ia[1]]; dM0 = lt.dδ[sp][ik, ia[1]]; f0 = dM0 ./ M0
    C = vcat(G1', G2'); dC = vcat(dG1', dG2'); B = hcat(ones(length(ik)), f0)
    Gc = lt.δ[sp][ik, ia] ./ M0; Wt = max.(abs.(Gc), floor .* [sqrt(sum(abs2, Gc[:, l]) / size(Gc, 1)) for l in 1:size(Gc, 2)]')
    tl = lt.lna[ia]; s1 = ZL.Spl(lnas, G1); s2 = ZL.Spl(lnas, G2); d1 = ZL.Spl(lnas, dG1); d2 = ZL.Spl(lnas, dG2)
    Go = [s1(l) + f * s2(l) for f in f0, l in tl]; err = maximum(abs.(Go .- Gc) ./ Wt)
    dGc = lt.dδ[sp][ik, ia] ./ M0; dW = max.(abs.(dGc), floor .* [sqrt(sum(abs2, dGc[:, l]) / size(dGc, 1)) for l in 1:size(dGc, 2)]')
    dGo = [d1(l) + f * d2(l) for f in f0, l in tl]; errd = maximum(abs.(dGo .- dGc) ./ dW)
    lkk = lk[ik]
    return ZL.GrowthLaw(sp, lnas, C, dC, lkk, B, (kband[1], kband[2]), err, errd, Float64(scale),
                        [ZL.Spl(lnas, C[i, :]) for i in 1:2], [ZL.Spl(lnas, dC[i, :]) for i in 1:2], [ZL.Spl(lkk, B[:, i]) for i in 1:2])
end

"""
    write_tfs13(wd, lt; levelmin) -> (; tf_in, s8_in, tf_out, s8_out, kc, Din, sigA)

camb_file transfer tables from the CLASS delta_m(k, z=200) (Omega-weighted CDM+baryons).  P13b finding: MUSIC2's INTERNAL CLASS route uses CLASS' d_tot (includes photons and neutrinos), 4-6 % low vs delta_m at k>0.01,
so every P13 field (search + zoom) uses this route.  sigma_8 key = sigma_8-tophat of the z=200 shape / D+(200) so that MUSIC's D+ scaling returns exactly the CLASS amplitude at z=200 (P12 trick).
outside = inside x exp(-(k/k_c)^6), k_c = Nyquist(levelmin)/2.
"""
function write_tfs13(wd, lt; levelmin, L=16384.0, Om=0.3099, As=2.1064e-9, ns=0.96822, h=0.67742)
    mkpath(wd); a0 = 1 / 201.0; kt = exp.(lt.lnk[:m]); Tt = [lin_T(lt, :m, k, a0) for k in kt]
    Din = ZoomLPT.lcdm_growth_ratio(200.0; Om)
    ΔR(k) = As * (k * h / 0.05)^(ns - 1); Wt(x) = x < 1e-3 ? 1.0 : 3 * (sin(x) - x * cos(x)) / x^3
    sig_of(T) = sqrt(sum(0.5 * (ΔR(kt[i]) * T[i]^2 * Wt(8kt[i])^2 + ΔR(kt[i+1]) * T[i+1]^2 * Wt(8kt[i+1])^2) * log(kt[i+1] / kt[i]) for i in 1:length(kt)-1))
    kc = 0.5 * π * 2^levelmin / L
    kcenv = get(ENV, "P13_KC", ""); kctag = ""     # kc convergence test: P13_KC = k_c in h/Mpc, or "none" (no filter)
    if kcenv != ""; kc = lowercase(kcenv) == "none" ? Inf : parse(Float64, kcenv); kctag = "_kc" * (isinf(kc) ? "none" : string(kc)); end
    Tout = isinf(kc) ? copy(Tt) : max.(Tt .* exp.(-(kt ./ kc) .^ 6), 1e-30 .* Tt)
    function wtf(path, T, label)
        open(path, "w") do io
            println(io, "# P13b $label: CLASS delta_m(k, z=200), camb_file columns (T/k^2 in cols 2,3,7)")
            for i in eachindex(kt); @printf(io, "%.12e %.12e %.12e 1 1 1 %.12e 1 1 1 1 1 1\n", kt[i], T[i] / kt[i]^2, T[i] / kt[i]^2, T[i] / kt[i]^2); end
        end
    end
    tf_in = joinpath(wd, "tf_inside.txt"); tf_out = joinpath(wd, "tf_outside_L$(levelmin)$(kctag).txt"); wtf(tf_in, Tt, "inside"); wtf(tf_out, Tout, "outside x exp(-(k/kc)^6), kc=$kc")
    sigA = sig_of(Tt)
    return (; tf_in, s8_in=sigA / Din, tf_out, s8_out=sig_of(Tout) / Din, kc, Din, sigA)
end
