# Chemistry-solver inventory: gates, regime switches, closures, limiters, clamps, floors

Companion of `chem_unified.md`.  `CK` = ChemistryKernels `src/` (branch `high-density`, before `unified.jl`),
`BA` = `lib/BlockAMR/src`.  Kind: gate / closure / limiter / clamp / floor / mode (compile-time `Val` or kwarg that selects an
algorithm path).  PHYS = physical requirement (positivity, conservation, physical limit); NUM = numerical workaround.
Counts are by site (paired `a/b` lines in `evolve_cell_fast`/`_analytic` counted once); ~215 sites in total, ~35 PHYS, ~180 NUM.

## Core solver (read in full; line numbers of `evolve_cell` in `subcycle.jl`)
| site | kind | what | why | |
|---|---|---|---|---|
| subcycle.jl:193-197 | floor | rho>=1e-35, e>=1e-20, HII,H2,HD>=0 (ifelse) | f16/f32 hydro hands rho<=0 / e<=0; NaN-safe | NUM |
| subcycle.jl:219 | floor | yHI = max(fh rho - HII - H2, tiny) | no 0 in rates | PHYS/NUM |
| subcycle.jl:261, 19 | limiter | `iter < itcap` (5000), silent truncation | bound GPU kernel time | NUM |
| subcycle.jl:266-276 | mode | evolve_z: z frozen vs evolving in the sub-cycle | cosmological vs static host | PHYS |
| subcycle.jl:275 | mode | T: `_temperature_dense` (DN) vs `gas_temperature` | exact vs 1-pass gamma_H2 (1 % at 2-6e3 K) | PHYS |
| subcycle.jl:288-298 | mode | highdens k22 merge; DN: k13_dense, k1r | opt-in 3-body, LTE partner | PHYS |
| subcycle.jl:299-330 | mode | `DN && PR`: Planck field: He Saha at T, GamHI = k2 K_ion | host RT | PHYS |
| subcycle.jl:304-312 | mode | He: self-consistent (PR) / equilibrium (HC) / neutral | three He treatments | NUM |
| subcycle.jl:372-383 | mode | RCe, hd_direct: which radiative form (thin+delta vs direct) | Float32 cancellation | NUM |
| subcycle.jl:391-412 | limiter | cool_sens: extra cooling call at e(1+0.05), divides the energy step | explicit scheme cannot follow Lyman-alpha steepness | NUM |
| subcycle.jl:436-460 | mode | DN: chem heating from actual Delta n_H2 (post-hoc) vs `h2heat` rates; fcr=nH/(nH+1e8) | energy consistency | PHYS (fcr smooth) |
| subcycle.jl:466 | gate | T<=1.01 Tmin && edot<0 -> edot=0 | no cooling at the T floor | NUM |
| subcycle.jl:480 | closure | yde_ref = max(yde, Saha) under PR | avoid thousands of sub-steps | NUM |
| subcycle.jl:488-503 | limiter/mode | dt_electron 10 % rule; SL in (:electron,:h2,:none) | step size | NUM |
| subcycle.jl:505 | limiter | dt_macro = min(rem, 0.5 dt) | never > half the macro step | NUM |
| subcycle.jl:512 | gate | dt_stiff = full macro step (DN) vs rem (non-DN) | **the CPU/CUDA 1.7 % flip** (judged on `rem`) | NUM |
| subcycle.jl:516-530 | closure | `direct_h2_pair` = `_use_threebody_h2_equilibrium` (3-body H2 equilibrium vs explicit sweep) | stiff 3-body pair | NUM (discontinuous) |
| subcycle.jl:539-540 | gate | PR: pair_freq*dt >= 10 -> closure | LTE | NUM |
| subcycle.jl:547 | gate | trace_h2: yH2 <= 1e-3 (HI+H2) | skip pair limiter | NUM |
| subcycle.jl:552 | limiter | dt_h2_pair = 0.1/nu (dense) or 0.2/nu | resolve the pair | NUM |
| subcycle.jl:553-571 | limiter | trace-H2 share limiter, max(share,1e-3) | cooling change <=f | NUM |
| subcycle.jl:582-591 | closure | `saha_ion`: nu_ion dt >= 10 && (PR or k1r ne >= 10 k2) -> Saha | 3-body regime | NUM (discontinuous) |
| subcycle.jl:593-602 | limiter | dtit = min(dt_species, dt_h2_pair, dt_macro, dt_energy) | step size | NUM |
| subcycle.jl:604-620 | gate | stiff = Kc*rem > 1: implicit vs explicit Compton energy update | Compton stiffness | NUM (discontinuous) |
| subcycle.jl:624,643,684 | floor | e = max(e, tiny) | positivity | NUM |
| subcycle.jl:628-641 | closure | binding/ionisation energy charged from Delta n after network_step | energy | PHYS |
| subcycle.jl:645-675 | closure | `dense_equilibrium` (bracket + 40 bisections in ln T) after the sweep | energy-conserving Saha placement | NUM |
| subcycle.jl:676-686 | closure | He ionisation energy telescoping (PR) | energy | PHYS |
| network_step.jl:46-58 | closure | `_threebody_h2_equilibrium` quadratic root, clamp(C - nHI, 0, C) | stiff pair | NUM |
| network_step.jl:60-80 | gate | `_use_threebody_h2_equilibrium` (activity ratios 0.01, nu dt >= 10) | when to apply the closure | NUM |
| network_step.jl:133-143 | mode | He equilibrium vs advected He+ | | NUM |
| network_step.jl:203, 215, 228-238 | clamp | Hatomic, HIatomic, HIeq, relaxed fraction min(.,80), HIp, HIIp | positivity/conservation of the lagged sweep | NUM |
| network_step.jl:279-286 | closure | SP: H2Ip overwritten by the 3-body equilibrium | overshoot of frozen-yHI sweep | NUM |
| network_step.jl:289-311 | clamp | 8 clamps/max: DI, DII, HDI, Hbudget, H2I, HM, H2II, HI/HII, ne | H conservation by clipping | PHYS (but by clamp) |
| dense.jl:118-125 | floor | lnkL = max(log k13_low, ln k_H - 8 ln10) | k13 fit is exactly 0 < 3480 K | NUM (continuous kink) |
| dense.jl:127-150 | gate | k1r_db: T>=1e4 detailed balance vs power law | fit validity | NUM |
| dense.jl:162-175 | closure | `helium_selfconsistent` 40 bisections | He supplies its own electrons | NUM |
| dense.jl:186-199 | gate | `_thermal_energy`: nH2 > 1e-3 n_no_h2 and x<10 gate on H2 rovib | variable gamma only when H2 matters | PHYS (jump) |
| dense.jl:202-232 | closure | `_saha_composition` (bisection, 50 iterations) | LTE composition | NUM |
| dense.jl:235-250 | clamp/gate | `_temperature_dense`: clamp [1 K, 1e9 K], 12 fixed-point iterations, same 1e-3 gate | T inversion | NUM |
| dense.jl:294-319 | closure/clamp | bracketing x3 up to 12 times, 40 bisections, T>=1 K, T<1e9 | | NUM |
| highdens.jl:81-86 | floor | k3b: nH2/max(nHI,1e-30) | /0; derivative blows up in AD/f32 | NUM |
| highdens.jl:90-100 | floor/gate | jeans: max(ntot,1e-30), min(L,Lmax), tau<1e-4 series | | NUM |
| highdens.jl:105-112 | clamp | CIE: min(T,7000 K) (RA04 fit validity), tauc<1e-4 series | | NUM (kink) |
| highdens.jl:88 | clamp | RA04 opacity min(1, (rho/1.34e-14)^-0.45) | published fit | PHYS |
| highdens.jl:159-165 | gate | gamma_eff: x<10 | exp overflow | NUM |

## Other files (Explore-agent inventory, spot-checked)
fast.jl (42 sites): `_riccati*` branches/clamps (:25-82, NUM); fcr heating efficiency (:106, PHYS); domain guards (:132-135, NUM); evolve_z (:139,
PHYS); `T<=1.01Tmin` (:184, NUM); QSSA intermediates (:193, NUM); dt limiters 0.5 dt / 10 % / 0.2/nu (:202-214,404-406, NUM); **stiff-Compton
implicit/explicit switch (:204)**; **RECFAST fudge for z<1600 (:328)** and He seams at z=4500 (:349,:450) and z=1600 (:462) (hard redshift seams);
stateless He QSSA only for Tc>5000 K and without tables (:370); itcap (:152). solve.jl (8): kernel-family selection by (deuterium, metals, dust),
`dense`+`metals/dust` incompatibility (:170). temperature.jl (9): rho/n<=0 -> 1 K (:46); clamp [1 K,1e9 K] (:50); **H2 gamma on only if
nH2 > 1e-3 n (:58)**; x<10 (:60); T>=1 K (:69). equilibrium.jl (8): `_equilibrium_ratio` den>0 else 0; max/gates in `helium_equilibrium`. rate_tables.jl (7):
table range, zero-rate gates mirroring fit cutoffs, T clamp. rates_h2.jl (9): k11,k12,k13 zero for T<=3480 K, k14 < 0.04 eV, k9/k15/k17/k18/k22
branches (fit pieces). rates_deuterium.jl (6): k50 >2e5 K, k52 1e4 K, k54 2e3 K, k55 200 K. rates_atomic.jl (3). representation.jl (1).
log2_species.jl (3): u16 codec floor 2^-110, ceiling 1, plain-round encode (:266-270). binned.jl (11): bin keys round(log10/tol) (edge jumps), floors 1e-300,
map-back clamps. shielding.jl (0).

BA/chem.jl (17): hfloor=1e-12 for HII/HDI at gather (:19,58); hot-cell skip tmax/ecap (:38-42); stored-D f16 representability gate 2^-14 (:50);
scatter repeats the gates (:87,213); non-finite guard keeps the old state (:102,218); `en >= efloor` = e(T_CMB(a)) (:103,219,398-404; overrides the
solver's 1 K floor after the fact); Tau += Delta(ge) dual-energy pair (:106,222); invrho/rho_q floors (:184,223-230); modes (:264-278,333-350):
rho_switch/hybrid per-cell algorithm swap, :full_f32 | :full_u16 | :analytic_u16; highdens forces :full_f32 + dense (:328). **u16 / sigma-Delta:** gather loads
u16 codes (:58-59); `:full_f32` decodes at :170-178 (`_sp_u16_to_massdens_k!`) and re-encodes only in the scatter via `_sd_spstore!(spr, idx, mass, rho_q)` (:226-230),
carrying the sub-quantum remainder in `lev.spr`.  Untouched by the unified solver (it lives inside the f32 update).

## Worst offenders (discontinuous change of the discrete solution)
1. `hybrid` rho_switch (fast.jl:676, chem.jl:345): whole network swapped per cell by density.
2. fast.jl:328/349/462 redshift seams (z=1600 RECFAST fudge, z=4500 He), fast.jl:370 He QSSA only without tables.
3. The three stiffness gates of `evolve_cell`: `direct_h2_pair` (subcycle.jl:530), `saha_ion` (:585), Compton `stiff` (:604); `trace_h2` (:547).  The first two flip the algorithm per sub-step
   and caused the CPU/CUDA 1.7 % energy error (limiter judged on `rem`).
4. chem.jl:50/87/38-42 representability / hot-cell / covered-cell gates (cells silently skip chemistry or enter with e=0, rho=0).
5. temperature.jl:58 / dense.jl:186 `nH2 > 1e-3 n` gamma gate (T jumps by up to ~1e-3 of H2 energy), clamps [1 K, 1e9 K], and chem.jl:103 T_CMB floor applied after the solve (injects energy).
6. Fit cutoffs in rate coefficients: k11-k13 at 3480 K, k14, k50, k52, k54 (steps in published fits).
7. binned.jl:128 bin-edge jumps; chem.jl:226-230 sigma-Delta vs plain-round encode.
8. Step limiters 0.2/nu, 0.5 dt, 10 % rules and the silent itcap truncation.
