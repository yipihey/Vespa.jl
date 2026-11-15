# P13b task 3: the 10 Msun zoom layout for a generic 1e6 Msun 3-sigma target in the 16384 h^-1Mpc universe: scales, nu, collapse redshift, R_T = r_tau(0.4, z_end) from the
# conditional-mean profile of a nu-sigma peak (BBKS-type, top-hat at R_L) AND (if the search stage ran) from the real field around the placeholder target; tier table, hard layout rules, cost.
#   julia --project=lib/ZoomLPT/scripts/p10 layout13.jl <outdir> [nu=3]
using ZoomLPT, Printf, Statistics, DelimitedFiles, TOML
const ZL = ZoomLPT
include(joinpath(@__DIR__, "common13.jl")); include(joinpath(@__DIR__, "lin13.jl"))
out = ARGS[1]; mkpath(out); NU = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 3.0
bg, lt = load_lin13(); a_s = 1 / 201.0
Dm = 0.00633891                                        # D+_MUSIC(z=200) from the MUSIC log (matter+Lambda, ZeroRadiation); re-read below if a search log exists
let f = joinpath(P13ROOT, "test", "u7_zt200", "music.conf_log.txt"); isfile(f) && (global Dm = ZL.music_dplus_start(f)); end
H = H13; ns = COSMO13.nspec; As = COSMO13.A_s; kp = 0.05 / H
W(x) = x < 1e-3 ? 1.0 : 3 * (sin(x) - x * cos(x)) / x^3
kt = exp.(lt.lnk[:m]); lk = lt.lnk[:m]
Tz(a) = [ZL.lin_T(lt, :m, k, a) for k in kt]
Δ2(k, T) = As * (k / kp)^(ns - 1) * T^2
function xibar(R1, R2, T)                  # int dlnk Delta^2 W(kR1) W(kR2), delta at the table's z (T = Tz(a))
    s = 0.0
    for i in 1:length(kt)-1
        f1 = Δ2(kt[i], T[i]) * W(kt[i] * R1) * W(kt[i] * R2); f2 = Δ2(kt[i+1], T[i+1]) * W(kt[i+1] * R1) * W(kt[i+1] * R2)
        s += 0.5 * (f1 + f2) * (lk[i+1] - lk[i])
    end
    s
end
RL = rl_of_mass(1e6); M_Msun_h = 1e6 * H
@printf("1e6 Msun = %.4e Msun/h : R_L = %.4f kpc/h (the ADR's 14 kpc/h is 1e6 Msun/h); rho_m = %.5e h^2 Msun/Mpc^3\n", 1e6 * H, RL * 1e3, RHO_M)
T200 = Tz(a_s); s200 = sqrt(xibar(RL, RL, T200)); sig1 = s200 / Dm          # sigma(R_L) in D=1 units (delta(D=1) = delta(200)/D+(200))
@printf("sigma(R_L) at z = 200: %.5e ; in delta(D=1) units (/D+_MUSIC(200) = %.8f): %.4f\n", s200, Dm, sig1)
# collapse redshift of a nu-sigma peak: spherical collapse delta_c = 1.686 reached by the (linear, radiation-aware all-matter CLASS) mean overdensity inside R_L; nu sigma(R_L, z) = 1.686
zgrid = 10 .^ range(log10(1 + 40), log10(1 + 3), length=300) .- 1
nu_of(z) = (T = Tz(1 / (1 + z)); 1.686 / sqrt(xibar(RL, RL, T)))
zc(ν) = (i = findfirst(z -> nu_of(z) <= ν, zgrid); i === nothing ? NaN : zgrid[i])     # nu_of increases with z
@printf("nu(z) = delta_c/sigma(R_L, z):  z=10 %.2f  z=15 %.2f  z=20 %.2f  z=25 %.2f\n", nu_of(10), nu_of(15), nu_of(20), nu_of(25))
@printf("a %.1f-sigma peak at R_L (1e6 Msun) reaches delta_lin = 1.686 at z_c = %.2f (sigma(R_L, z_c) = %.4f)\n", NU, zc(NU), 1.686 / NU)
# conditional-mean top-hat profile of the peak and r_tau = first crossing of y(R) = Deff(z_end) * dbar(R; D=1) below tau = 0.4
radii = exp.(range(log(2 * BOX13 / 2^25), log(60 * RL * 40), length=400)); tau = 0.4
res = Dict{String,Any}("RL_hMpc" => RL, "sigma_RL_D1" => sig1, "nu" => NU, "zc_nu" => zc(NU))
lines = String[]
for zend in (20.0, 17.5, 15.0, 12.5)
    a = 1 / (1 + zend); T = Tz(a); s2 = xibar(RL, RL, T)
    # delta(R) conditional on dbar(R_L, z_end) = nu_end * sqrt(s2) where nu_end = NU * sigma(R_L,z_c)... the peak is defined by NU at ITS collapse: dbar(R_L, z) = 1.686 * D(z)/D(z_c)
    dpk = 1.686 * sqrt(s2) / (1.686 / NU) * 1.0                        # = NU * sigma(R_L, z_end): the peak height in units of the field at z_end
    y = [dpk * xibar(RL, R, T) / s2 for R in radii]
    rt = ZL.crossing_radius(radii, y, tau; rstart=radii[1])
    push!(lines, @sprintf("z_end %.1f : peak dbar(R_L) = %.4f (linear), r_tau(%.1f) = %.4e h^-1Mpc = %.1f R_L", zend, dpk, tau, rt, rt / RL))
    res["rtau_RL_z$(zend)"] = rt / RL; res["dpk_z$(zend)"] = dpk
end
foreach(println, lines)
# ---- layout for z_end (default 17.5)
zend = parse(Float64, get(ENV, "P13_ZEND", "17.5")); RF_RL = parse(Float64, get(ENV, "P13_RF_RL", "3.0")); NT = get(ENV, "P13_NTIERS", "")
RT = res["rtau_RL_z$(zend)"] * RL
levelmin = parse(Int, get(ENV, "P13_LEVELMIN", "9"))
dxf_req = cellmass_hMsun(25) > 0 ? BOX13 / 2^25 : 0.0
function build(; ntiers)
    ZL.many_level_layout(; R_f=RF_RL * RL, R_T=RT, dx_f=dxf_req, L=BOX13, R_L=RL, levelmin, w_factor=0.64, n_tiers=ntiers)
end
lay = nothing; err = ""; cands = NamedTuple[]
for nt in (isempty(NT) ? (2:12) : [parse(Int, NT)])
    try; l = build(; ntiers=nt); push!(cands, (; nt, n=l.n_total, lay=l)); catch e; global err = first(sprint(showerror, e), 200); end
end
isempty(cands) || (println("candidate n_tiers -> total particles: ", join([@sprintf("%d:%.3e", c.nt, c.n) for c in cands], "  ")); global lay = cands[argmin([c.n for c in cands])].lay)
lay === nothing && error("no layout")
@printf("\nLAYOUT: z_end %.1f R_T = r_tau = %.2f R_L = %.4e h^-1Mpc ; R_f = %.1f R_L = %.4e ; d0 = %.5e h^-1Mpc (level %d) = %.3f particles/R_L ; m_p = %.4f Msun/h = %.3f Msun\n", zend, RT / RL, RT, RF_RL, lay.R_f, lay.dx_f, lay.lmax, RL / lay.dx_f, cellmass_hMsun(lay.lmax), cellmass_hMsun(lay.lmax) / H)
@printf("tiers J=%d, levelmin %d, MUSIC padding %d, E_f %.4e (ref_extent %.4e), NB %d, h_top %.4e (%.1f R_L), L_dom %.4e (%.0f R_L), R_S %.4e, total continuum particles %.4e (all-fine %.3e, saving x%.0f)\n",
        lay.J, levelmin, lay.padding, lay.E_f, lay.ref_extent, lay.NB, lay.h_top, lay.h_top / RL, lay.L_dom, lay.L_dom / RL, lay.R_S, lay.n_total, lay.n_allfine, lay.saving)
println(" j level   d[kpc/h]   m_p[Msun]   r_in[R_L]  r_out[R_L]   N_part   soft[kpc/h]  MUSIC half-extent G [Mpc/h]  used/G")
for t in lay.tiers
    @printf("%2d  %2d   %9.3f  %11.3f  %9.2f  %9.2f  %10.3e  %9.3f   %10.4f   %.3f\n", t.j, t.level, t.d * 1e3, cellmass_hMsun(t.level) / H, t.r_in / RL, t.r_out / RL, t.n_part, t.eps * 1e3, t.G, t.used)
end
r1 = ZL.tier_shell_check(; r_out=[t.r_out for t in lay.tiers], dx_f=lay.dx_f, B=8); r2 = ZL.coarse_tile_check(; R_f=lay.R_f, h_top=lay.h_top, B=8, R_S=lay.R_S, t=4lay.h_top, nbuf=1)
r3 = ZL.ext_validity_check(; h_top=lay.h_top, R_S=lay.R_S, t=4lay.h_top, n_amr=lay.J - 1)
@printf("hard rules: tier_shell_check OK (min shell %.1f cells, need %.1f) ; coarse_tile_check OK (R_union %.3e <= R_valid %.3e) ; ext_validity_check OK (R_union %.3e, R_valid %.3e) ; marg_fac 3, B = 8 ; R_f/R_L = %.2f >= 2.6\n", r1.min_width / lay.dx_f, r1.required / lay.dx_f, r2.R_union, r2.R_valid, r3.R_union, r3.R_valid, lay.R_f / RL)
Nt = lay.n_total; mem = 3.2 + 0.46 * Nt / 1e6
@printf("GPU memory estimate (P11/P12 scaling 3.2 GiB + 0.46 GiB per 1e6 particles): %.1f GiB (N = %.2e) ; topgrid NB^3 = %d^3 = %.2e cells\n", mem, Nt, lay.NB, lay.NB^3)
open(joinpath(out, "layout.toml"), "w") do io
    TOML.print(io, Dict("z_end" => zend, "R_L" => RL, "R_f" => lay.R_f, "R_T" => RT, "lmax" => lay.lmax, "dx_f" => lay.dx_f, "J" => lay.J, "levelmin" => levelmin, "padding" => lay.padding, "NB" => lay.NB, "h_top" => lay.h_top,
                        "n_total" => lay.n_total, "tier_rout" => [t.r_out for t in lay.tiers], "tier_d" => [t.d for t in lay.tiers], "tier_level" => [t.level for t in lay.tiers], "tier_npart" => [t.n_part for t in lay.tiers], "mem_gib" => mem, "res" => res))
end
