# Effect of the l=1 (3L tin-foil dipole) fix on the T2a table halo01_B15, and the uniform-force drift it implies.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen halo_l1.jl [halo01]
using CUDA, DiscoDJNative, HDF5, FFTW, Printf, Statistics, Random, LinearAlgebra
using ZoomLPT
const ZL = ZoomLPT
include(joinpath(@__DIR__, "..", "t2a", "common.jl")); include(joinpath(@__DIR__, "..", "t2a", "lib.jl"))
name = length(ARGS) >= 1 ? ARGS[1] : "halo01"; B = 15.0
tg = h5open(joinpath(WG, "targets.h5"), "r"); q_c = read(tg[name]["q_c"]); R_L = read_attribute(tg[name], "R_L"); close(tg)
RN = R_L + B; f = load_field(); D0 = ZL.growth_D(1 / (1 + ZSTART_PM); Ωm = OMEGA_M)
gen() = ZL.generate_table(f; N_t = NT, Drange = (D0, 1.0), Omega_m = OMEGA_M, device = :gpu, lean = true, store_inside = true,
                          q_c, R_N = RN, w = 0.64RN, t = 4H_MESH, order = 3, k_c = KC, n = NFILT, l_max = LMAX)
ZL.IMAGE_DIPOLE_FIX[] = false; t_old = gen()
ZL.IMAGE_DIPOLE_FIX[] = true;  t_new = gen()
L = L_BOX; V = H_MESH^3
l1 = [ZL.lm_index(1, 1), ZL.lm_index(1, -1), ZL.lm_index(1, 0)]       # x, y, z
dA = t_new.alm[l1, :] .- t_old.alm[l1, :]                              # a_{1,m} change;  g = -a  =>  Δg = -dA
@printf("%s B=%g: R_N=%.1f R_S=%.1f D in [%.4f,1], M=%d\n", name, B, RN, t_new.R_S, D0, t_new.criterion["mesh_M"])
# reference scale: rms linear-theory force over zone N  D*rms|psi1|
inn = t_new.inside_lpt
gN1 = sqrt(mean(sum(abs2, inn.psi1; dims = 1)))
println("rms |psi1| over zone N = ", gN1)
for k in (1, 6, 11, 16)
    @printf("  D=%.4f: l=1 change of the table  Δg = %s  = %.2e g_N ;  |a_1m| old = %s\n", t_new.D[k], -dA[:, k], norm(dA[:, k]) / (t_new.D[k] * gN1), t_old.alm[l1, k])
end
# N∪S dipole at the nodes -> the same (wrong) term in the zoom's runtime N∪S images
function pNS(tab, k)
    D = tab.D[k]; xc = tab.x_c[:, k]
    p = zeros(3)
    for (sd, w) in ((tab.shell, 1.0), (tab.inside_lpt, 1.0))
        x = copy(sd.q); x .+= D .* sd.psi1 .+ D^2 .* sd.psi2
        for (n, ph) in enumerate(sd.psi_higher); x .+= D^(n + 2) .* ph; end
        p .+= vec(sum((x .- xc) .* reshape(sd.V, 1, :); dims = 2))
    end
    return p
end
cNS = hcat((pNS(t_new, k) ./ (3 * (3L)^3) for k in 1:NT)...)          # uniform g error of the old N∪S image term (x,y,z)
cF = -dA                                                                  # old-new difference of the F term: Δg = -dA = -c_F? sign below
# old error in g: the table had  e_F = +p_F/(3 (3L)^3)  (table - truth);  fix changed g by  -e_F  ->  e_F = +dA's counterpart: Δg_fix = dA_g.
# g = -a  and the fix added +c to a_{1,m}  =>  Δg_fix = -c = -e_F  =>  e_F = -Δg_fix = dA  (as g-vector, order x,y,z)
eF = dA                                                                   # (x,y,z) rows: l1 index order was (1,1),(1,-1),(1,0) = x,y,z
eNS = cNS
etot = eF .+ eNS
for k in (1, 6, 11, 16)
    @printf("  D=%.4f: |e_F|=%.3e |e_NS|=%.3e |e_F+e_NS|=%.3e  (g_N=%.3e)\n", t_new.D[k], norm(eF[:, k]), norm(eNS[:, k]), norm(etot[:, k]), t_new.D[k] * gN1)
end
# drift: Δx = ∫ da p/(a³E),  p = ∫ da 1.5 Ωm Δg/(a²E);  Δg(D) Chebyshev in D
Y(e) = ZL.ChebTable(e, D0, 1.0)
function drift(e, zs)
    tb = Y(e); a0 = 1 / (1 + ZSTART_PM)
    la = range(log(a0), 0.0; length = 4001); a = exp.(la); da = diff(a)
    Dg = [ZL.growth_D(x; Ωm = OMEGA_M) for x in a]
    g = hcat((tb(Dg[i]) for i in eachindex(a))...)                     # 3 x n
    kick = 1.5 * OMEGA_M ./ (a .^ 2 .* ZL.pm_E.(a, OMEGA_M))
    p = zeros(3, length(a)); x = zeros(3, length(a))
    for i in 2:length(a)
        p[:, i] = p[:, i-1] .+ 0.5 .* (kick[i] .* g[:, i] .+ kick[i-1] .* g[:, i-1]) .* da[i-1]
    end
    vel = p ./ (a .^ 3 .* ZL.pm_E.(a, OMEGA_M))'
    for i in 2:length(a)
        x[:, i] = x[:, i-1] .+ 0.5 .* (vel[:, i] .+ vel[:, i-1]) .* da[i-1]
    end
    return [norm(x[:, argmin(abs.(a .- 1 / (1 + z)))]) for z in zs]
end
zs = [1.0, 0.5, 0.0]
@printf("uniform-force displacement of zone N, old tables (F term only / N∪S term only / both) at z = %s, in h_mesh = %.3f:\n", string(zs), H_MESH)
println("  F only    : ", round.(drift(eF, zs) ./ H_MESH, sigdigits = 3))
println("  N∪S only  : ", round.(drift(eNS, zs) ./ H_MESH, sigdigits = 3))
println("  both (zoom as run): ", round.(drift(etot, zs) ./ H_MESH, sigdigits = 3))
println("  (if only the table were fixed and the runtime N∪S term not): ", round.(drift(eNS, zs) ./ H_MESH, sigdigits = 3))
# the stored (WP-G) table for comparison
old = ZL.read_table(joinpath(WG, "tables", "$(name)_B15.h5"))
println("stored WP-G table l=1 at D0: ", old.alm[l1, 1], "  new-fixed: ", t_new.alm[l1, 1], "  GPU-old: ", t_old.alm[l1, 1])
