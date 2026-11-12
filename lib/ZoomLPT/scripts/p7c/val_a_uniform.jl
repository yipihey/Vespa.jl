# P7c validation (a): a uniform streaming gas (no perturbations, no gravity) in the isolated gas domain with inflow/outflow boundaries.
#   julia -t 8 --project=<scripts env + BlockAMR> val_a_uniform.jl     (env: P7C_BE=cpu|cuda, P7C_N=16, P7C_ZEND=100)
#
# FROZEN CRITERIA (written before the first run):
#   A1 uniformity:  max over the domain of |D/D_out - 1| < 1e-4 and |v - v_ref|/|v0| < 1e-3 (relative to the initial streaming speed) at every output z
#                   (the boundary imposes the reference law; a wrong interior drag/chemistry/units shows up as a departure).
#   A2 drag law:    centre-cell velocity vs an independent float64 integration of  dv/dlna = -v - (Gamma/H)(v - v_t(a)),  Gamma/H from CLASS x_e(z)
#                   and the CLASS-E(a): |v_sim - v_ref| < 0.02 |v0| for z in [1000, 150] (2 % allows for the x_e(z) difference ChemistryKernels vs CLASS).
#   A3 thermal:     T_gas vs CLASS T_b: |T/T_b - 1| < 3 % for z >= 150;  x_e vs CLASS reported; gate |x_e/x_e,CLASS - 1| < 15 % (the H-only Peebles
#                   baseline is 11-13 % high at z <= 500, P7b).  T_gas must follow T_cmb coupling (T/T_cmb -> 1 at z >~ 500).
using ZoomLPT, BlockAMR, Printf, Statistics
BE = Symbol(get(ENV, "P7C_BE", "cpu")); BE === :cuda && @eval using CUDA
include(joinpath(@__DIR__, "common.jl"))
ENV["BAM_TCMB_FLOOR"] = "0"
N = parse(Int, get(ENV, "P7C_N", "16")); B = parse(Int, get(ENV, "P7C_B", "8")); zend = parse(Float64, get(ENV, "P7C_ZEND", "100"))
dlna = parse(Float64, get(ENV, "P7C_DLNA", "0.01"))
ics = read_ics(joinpath(P7B, "demo/twofluid_b1_z1000_L14.h5"))
th = read_thermo()
L = 0.125
gc, bg = make_gascosmo(ics, L)
a0 = ics.astart; z0 = ics.zstart
# the target at a_start must equal the frame photon velocity
t0 = drag_target(ics, a0); @printf("drag target at a_start %s vs frame.v_gamma_c %s\n", string(round.(t0; digits = 4)), string(round.(Tuple(ics.frame["v_gamma_c"]); digits = 4)))
@assert maximum(abs.(collect(t0) .- ics.frame["v_gamma_c"])) < 1e-3
v0 = Tuple(ics.frame["v_bc"]); sp0 = norm_v0 = sqrt(sum(abs2, v0))
@printf("Gamma/H at z_start with CLASS x_e=%.4f: %.3f  (ADR-0008 text quoted 6e3)\n", ics.gas["xe"], BlockAMR.gas_drag_over_H(gc, a0, ics.gas["xe"]))
Om, OL = gc.Om_chem, gc.OL_chem
zc = [1000.0, 700, 400, 200, 100]
@printf("chem H(z)/CLASS E: %s\n", join([@sprintf("z=%g:%.4f", z, CK.hubble_z_of(z; hubble = 100gc.h, Om, OL) / (BlockAMR.gas_H0_s(gc) * gc.E(1 / (1 + z)))) for z in zc], "  "))

# independent reference: float64 RK4 in ln a of dv/dlna = -v - (Gamma/H)(v - v_t)
function ref_velocity(avals)
    f(la, v) = (a = exp(la); xe = interp_z(th, 1 / a - 1, th.xe); g = BlockAMR.gas_drag_over_H(gc, a, xe); t = drag_target(ics, a); ntuple(d -> -v[d] - g * (v[d] - t[d]), 3))
    v = collect(v0); la = log(a0); out = Dict{Float64,Vector{Float64}}()
    for an in avals
        n = max(1, ceil(Int, (log(an) - la) / 2e-4)); h = (log(an) - la) / n
        for _ in 1:n
            k1 = f(la, v); k2 = f(la + h/2, v .+ h/2 .* k1); k3 = f(la + h/2, v .+ h/2 .* k2); k4 = f(la + h, v .+ h .* k3)
            v = v .+ h/6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4); la += h
        end
        out[an] = copy(v)
    end
    out
end
aout = sort([1 / (1 + z) for z in [900.0, 800, 700, 600, 500, 400, 300, 200, 150, 100] if z >= zend])
# BOUNDARY / SELF-CONSISTENT reference: the same float64 law, but with the SIMULATION's own x_e(a) (the outside track), so that the boundary state is the exact
# solution for the gas that is actually in the box.  (Criterion A1 as first frozen compared against the CLASS-x_e law, which differs by the ChemistryKernels-vs-CLASS
# x_e error of up to ~10 % at z <= 600; that was a mis-specified reference, not a defect of the integrator - see report.)
mutable struct Trk; a::Float64; v::Vector{Float64}; xe::Float64; end
trk = Trk(a0, collect(v0), ics.gas["xe"])
function vbc_fun(a)
    a == trk.a && return Tuple(trk.v)
    xe1 = BlockAMR.gas_xe(gc, out); xe0 = trk.xe
    la0 = log(trk.a); la1 = log(a); n = max(1, ceil(Int, (la1 - la0) / 2e-4)); h = (la1 - la0) / n; la = la0; v = trk.v
    f(l, v) = (aa = exp(l); xe = xe0 + (xe1 - xe0) * (l - la0) / (la1 - la0); g = BlockAMR.gas_drag_over_H(gc, aa, xe); t = drag_target(ics, aa); ntuple(d -> -v[d] - g * (v[d] - t[d]), 3))
    for _ in 1:n
        k1 = f(la, v); k2 = f(la + h/2, v .+ h/2 .* k1); k3 = f(la + h/2, v .+ h/2 .* k2); k4 = f(la + h, v .+ h .* k3)
        v = v .+ h/6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4); la += h
    end
    trk.a = a; trk.v = collect(v); trk.xe = xe1
    Tuple(trk.v)
end

hier = AMRHierarchy(; nbase = (N, N, N), B = B, backend = BE, T = Float32, nsp = 2, gamma = 5/3, cfl = 0.3)
init_base_level!(hier); build_level_tables!(hier, 0)
fb = gc.Ωb / (gc.Ωb + gc.Ωc); fh = 1 - gc.YHe
u0 = BlockAMR.gas_units(gc, a0)
e0 = BlockAMR.gas_e_of_T(gc, ics.gas["T"], ics.gas["xe"]) / u0.v^2
out = GasOutside(fb, e0, fh * ics.gas["xe"], 1.0e-12, a0)
vb0 = BlockAMR.gas_code_velocity(gc, a0, v0)
h1 = CK.encode_log2sp(Float32(out.X_HII)); h2 = CK.encode_log2sp(Float32(out.X_H2))
BlockAMR.set_gas_bc!(hier; rho = fb, v = vb0, e = e0, sp = (h1, h2))
set_level0_gas!(hier; D = fill(fb, N^3), vx = fill(vb0[1], N^3), vy = fill(vb0[2], N^3), vz = fill(vb0[3], N^3), e = fill(e0, N^3), sp1 = fill(h1, N^3), sp2 = fill(h2, N^3))
gs = GasZoom(; gc, hier, outside = out, vbc = vbc_fun, vtarget = a -> drag_target(ics, a), a0, dlnamax = dlna, chem = (;))
lev = hier.levels[1]
function act_idx()
    ng, nd, Bk = lev.ng, lev.nd, lev.B; ids = Int[]
    for s in lev.live, c in 0:Bk^3-1
        i = c % Bk + ng; j = (c ÷ Bk) % Bk + ng; k = c ÷ (Bk * Bk) + ng
        push!(ids, (Int(s) - 1) * lev.stride + (k * nd + j) * nd + i + 1)
    end; ids
end
ids = act_idx()
function snapshot(a)
    D = Float64.(Array(lev.D)[ids]) .* 1.0; S = [Float64.(Array(getfield(lev, f))[ids]) for f in (:S1, :S2, :S3)]; G = Float64.(Array(lev.Ge)[ids])
    h = Float64.(CK.decode_log2sp.(Float32, Array(lev.sp[1])[ids])) ./ fh
    u = BlockAMR.gas_units(gc, a)
    v = [BlockAMR.gas_kms(gc, a, (S[1][i] / D[i], S[2][i] / D[i], S[3][i] / D[i])) for i in eachindex(D)]
    T = [BlockAMR.gas_T_of_e(gc, G[i] / D[i] * u.v^2, h[i]) for i in eachindex(D)]
    (D = D, v = v, T = T, xe = h)
end
rows = NamedTuple[]
println("   z      |v_sim|  |v_selfc| |v_CLASSxe| |v_CLASS| dv(A2) | maxdev(D) maxdev(v)/|v0| | T_sim   T_CLASS  T_cmb  | xe_sim  xe_CLASS  q(step) G/H")
t0w = time()
for an in aout
    gaszoom_run!(gs, an)
    s = snapshot(gs.a); z = 1 / gs.a - 1
    vr = vbc_fun(gs.a); vc = vbc_class(ics, gs.a); vcl = Tuple(ref_velocity([gs.a])[gs.a])
    ic = length(s.D) ÷ 2
    vs = s.v[ic]; nv(x) = sqrt(sum(abs2, x))
    dv = nv(vs .- vcl) / norm_v0; dvs = nv(vs .- vr) / norm_v0
    devD = maximum(abs.(s.D ./ fb .- 1)); devv = maximum(nv(s.v[i] .- vr) for i in eachindex(s.v)) / norm_v0
    Tcl = interp_z(th, z, th.Tb); xcl = interp_z(th, z, th.xe); Tcmb = gc.Tcmb0 * (1 + z)
    lg = gs.log[end]
    @printf("%7.1f %8.3f %8.3f %8.3f %8.3f %8.1e | %8.1e %8.1e | %8.2f %8.2f %8.2f | %8.5f %8.5f  %7.2f %7.3f\n", z, nv(vs), nv(vr), nv(vcl), nv(vc), dv, devD, devv, mean(s.T), Tcl, Tcmb, mean(s.xe), xcl, lg.q, lg.gamma_over_H)
    push!(rows, (z = z, vsim = nv(vs), vref = nv(vr), vclass = nv(vc), dv = dv, devD = devD, devv = devv, T = mean(s.T), Tcl = Tcl, Tcmb = Tcmb, xe = mean(s.xe), xcl = xcl))
end
@printf("steps %d, wall %.1f s\n", gs.nstep, time() - t0w)
open(joinpath(P7C, "val_a_$(BE)_N$(N)_dlna$(dlna).tsv"), "w") do io
    println(io, join(keys(rows[1]), '\t')); for r in rows; println(io, join(values(r), '\t')); end
end
ok1 = all(r.devD < 1e-4 && r.devv < 1e-3 for r in rows)
ok2 = all(r.dv < 0.02 for r in rows if r.z >= 150)
ok3 = all(abs(r.T / r.Tcl - 1) < 0.03 for r in rows if r.z >= 150); ok3b = all(abs(r.xe / r.xcl - 1) < 0.15 for r in rows)
@printf("A1 uniformity %s | A2 drag law %s | A3 T %s | x_e %s\n", ok1 ? "PASS" : "FAIL", ok2 ? "PASS" : "FAIL", ok3 ? "PASS" : "FAIL", ok3b ? "PASS" : "FAIL")
