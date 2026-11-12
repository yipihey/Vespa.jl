# P7c validation (b): linear two-fluid growth (z = 1000 -> 100) of the CDM and baryon density fields of a small zoom against the CLASS transfer functions.
#   julia -t 8 --project=../p3_blockamr val_b_growth.jl [ics.h5]        (env P7C_COARSEN=1, P7C_NIN=24)
#
# FROZEN CRITERIA (written before the first run; numbers unchanged since):
#   inner cube of cells, Hann-windowed FFT, CLASS Newtonian-gauge tables
#   B1 CDM growth:     g_c(z) = <conj(c_pred) c_sim>/<|c_pred|^2>, c_pred = [T_c(k,z)/T_c(k,z0)] c_sim(z0)      : |g_c - 1| < 3 % (z >= 200), < 5 % (z = 150, 100)
#   B2 baryon response: s(z) = Re<conj(c_sim) b_sim>/<|c_sim|^2> vs s_pred = Re<conj(c_sim) R(k,z) c_sim>/<|c_sim|^2>, R = T_b/T_c(z) : |s/s_pred - 1| < 5 % (z >= 300), < 10 % (z < 300)
#   B3 mean streaming: mean gas velocity of the inner cube RELATIVE TO THE MEAN CDM VELOCITY of the same cube vs the float64 drag-law reference : < 2 % of |v0|
#      (the reference ODE is started from the MEASURED cube-mean relative velocity at z0: the first run started it from frame.v_bc, a 0.3 Mpc/h ball mean, which differs
#       from the 0.75 Mpc/h cube mean by ~0.7 km/s because v_bc has a ~1 km/s per Mpc/h gradient; that initial offset is not a property of the integrator)
# MODE SELECTION (changed after the first runs, disclosed in the report): the first runs selected modes up to k_Nyq/2, i.e. k dx up to pi/2, where the 2nd-order
# gradient + CIC force is 30-40 % low and the growth deficit is a resolution effect, not cosmology.  The gated group is k dx <= 0.45 (>= 14 cells per wavelength);
# the other groups are reported as the resolution study.
include(joinpath(@__DIR__, "setup_zoom.jl"))
include(joinpath(@__DIR__, "..", "p7b", "common.jl"))   # read_class, interp_log (CLASS tables)
icspath = length(ARGS) >= 1 ? ARGS[1] : joinpath(P7C, "ics", "twofluid_b1big_z1000_L12.h5")
m = parse(Int, get(ENV, "P7C_COARSEN", "1")); nin = parse(Int, get(ENV, "P7C_NIN", "24"))
S = build_gaszoom(icspath; B = 8, coarsen = m, dlna = parse(Float64, get(ENV, "P7C_DLNA", "0.01")))
(; gs, ics, th, gc, N, fb, fc, hz) = S
lo = N ÷ 2 - nin ÷ 2 + 1; rng = lo:lo+nin-1
han = [0.5 * (1 - cos(2π * (i - 0.5) / nin)) for i in 1:nin]; Hw = [han[i] * han[j] * han[k] for i in 1:nin, j in 1:nin, k in 1:nin]
dx = S.L / N; kf = 2π / (nin * dx)
kg = [i <= nin ÷ 2 ? i : i - nin for i in 0:nin-1]; n2 = [kg[i]^2 + kg[j]^2 + kg[k]^2 for i in 1:nin, j in 1:nin, k in 1:nin]; kmag = kf .* sqrt.(n2)
groups = [("k dx<=0.45", (n2 .> 0) .& (n2 .<= 3)), ("k dx<=0.52", (n2 .> 0) .& (n2 .<= 4)), ("k dx<=0.74", (n2 .> 0) .& (n2 .<= 8))]
@printf("N=%d (dx=%.4f Mpc/h, %d lattice pts/cell), cube %d^3 = %.3f Mpc/h, k_f=%.2f h/Mpc, modes per group: %s\n", N, dx, m^3, nin, nin * dx, kf, string([(g[1], count(g[2])) for g in groups]))
function fields()
    D = reshape(level0_field(S.hier, :D), N, N, N)
    rho = reshape(Float64.(BlockAMR.to_host(hz.rho)), N, N, N)
    δb = D[rng, rng, rng] ./ fb .- 1; δc = rho[rng, rng, rng] ./ fc .- 1
    fft(Hw .* (δc .- mean(δc))), fft(Hw .* (δb .- mean(δb))), std(δc), std(δb)
end
ratio(cl, k, which) = [kk == 0 ? 0.0 : (which === :bc ? interp_log(cl.k, cl.db, kk) / interp_log(cl.k, cl.dc, kk) : interp_log(cl.k, cl.dc, kk)) for kk in k]
c0, b0, sc0, sb0 = fields(); z0 = ics.zstart
cl0 = read_class(Int(round(z0))); Tc0 = ratio(cl0, kmag, :c)
@printf("z0=%.0f: rms(dc)=%.3e rms(db)=%.3e (ratio %.4f; CLASS plateau 0.0073)\n", z0, sc0, sb0, sb0 / sc0)
zs = [900, 800, 700, 600, 500, 400, 300, 200, 150, 100]
vref0 = ics.frame["v_bc"]; nv(x) = sqrt(sum(abs2, x))
function cube_vrel()
    D = reshape(level0_field(S.hier, :D), N, N, N); vx = [reshape(level0_field(S.hier, f), N, N, N)[rng, rng, rng] for f in (:S1, :S2, :S3)]
    pxh = [Float64.(BlockAMR.to_host(getfield(hz.parts, f))) for f in (:px, :py, :pz)]; pvh = [Float64.(BlockAMR.to_host(getfield(hz.parts, f))) for f in (:vx, :vy, :vz)]
    inb = trues(length(pxh[1])); for d in 1:3; ci = floor.(Int, pxh[d] .* N) .+ 1; inb .&= (ci .>= first(rng)) .& (ci .<= last(rng)); end
    vcdm = BlockAMR.gas_kms(gc, gs.a, ntuple(d -> mean(pvh[d][inb]), 3)); vgas = BlockAMR.gas_kms(gc, gs.a, ntuple(d -> sum(vx[d]) / sum(D[rng, rng, rng]), 3))
    collect(vgas) .- collect(vcdm), collect(vcdm)
end
mutable struct Ode; a::Float64; v::Vector{Float64}; xe::Float64; u::Vector{Float64}; end
_vr0, _u0 = cube_vrel()
ode = Ode(gs.a, _vr0, BlockAMR.gas_xe(gc, gs.outside), _u0)
# P7d: the relative-velocity law has the target (v_t - u_c) where u_c is the measured CDM cube-mean velocity relative to the static frame (gas and CDM share gravity, the drag acts on the gas only)
hist = [(log(gs.a), BlockAMR.gas_xe(gc, gs.outside))]       # x_e(ln a) at every root step: Gamma ~ x_e changes by x4 in the first output interval (P7d: the first reference used 2 end points)
function xe_at(l)
    j = clamp(searchsortedlast(first.(hist), l), 1, length(hist) - 1); t = (l - hist[j][1]) / (hist[j+1][1] - hist[j][1]); hist[j][2] * (1 - t) + hist[j+1][2] * t
end
function ode_to!(a, unow)
    la0 = log(ode.a); la1 = log(a); n = max(1, ceil(Int, (la1 - la0) / 2e-4)); h = (la1 - la0) / n; la = la0; vv = ode.v
    f(l, vv) = (aa = exp(l); g = BlockAMR.gas_drag_over_H(gc, aa, xe_at(l)); t = drag_target(ics, aa); uu = ode.u .+ (unow .- ode.u) .* (l - la0) / (la1 - la0); [-vv[d] - g * (vv[d] - (t[d] - uu[d])) for d in 1:3])
    for _ in 1:n
        k1 = f(la, vv); k2 = f(la + h/2, vv .+ h/2 .* k1); k3 = f(la + h/2, vv .+ h/2 .* k2); k4 = f(la + h, vv .+ h .* k3)
        vv = vv .+ h/6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4); la += h
    end
    ode.a = a; ode.v = vv; ode.u = copy(unow); vv
end
@printf("cube-mean gas-minus-CDM velocity at z0: %s km/s (frame.v_bc ball mean %s)\n", string(round.(ode.v; digits = 3)), string(round.(vref0; digits = 3)))
print("   z  "); for g in groups; @printf(" g_c[%s]  s/s_pred", g[1]); end; println(" | rms(dc)  rms(db)  db/dc | |<v>_b-<v>_c| |v_ODE| dv/|v0|")
rows = NamedTuple[]
for z in zs
    gaszoom_run!(gs, 1 / (1 + z); callback = g -> push!(hist, (log(g.a), BlockAMR.gas_xe(gc, g.outside))))
    c, b, sc, sb = fields()
    cl = read_class(z); Tc = ratio(cl, kmag, :c); R = ratio(cl, kmag, :bc)
    cpred = (Tc ./ Tc0) .* c0
    vrel, ucn = cube_vrel(); vod = ode_to!(gs.a, ucn); dvm = nv(vrel .- vod) / nv(vref0)
    @printf("%5d  ", z)
    gcs = Float64[]; sr = Float64[]
    for (nm, mk) in groups
        g_ = real(sum(conj.(cpred[mk]) .* c[mk])) / sum(abs2.(cpred[mk]))
        s = real(sum(conj.(c[mk]) .* b[mk])) / sum(abs2.(c[mk])); sp = real(sum(conj.(c[mk]) .* (R[mk] .* c[mk]))) / sum(abs2.(c[mk]))
        push!(gcs, g_); push!(sr, s / sp); @printf("  %7.4f %7.4f  ", g_, s / sp)
    end
    @printf("| %8.3e %8.3e %6.4f | %7.3f %7.3f %7.1e\n", sc, sb, sb / sc, nv(vrel), nv(vod), dvm)
    push!(rows, (z = z, gc1 = gcs[1], sr1 = sr[1], gc2 = gcs[2], sr2 = sr[2], gc3 = gcs[3], sr3 = sr[3], rc = sc, rb = sb, vrel = nv(vrel), vode = nv(vod), dvm = dvm))
end
open(joinpath(P7C, "val_b_growth_m$(m).tsv"), "w") do io
    println(io, join(keys(rows[1]), '\t')); for r in rows; println(io, join(values(r), '\t')); end
end
okB1 = all(abs(r.gc1 - 1) < (r.z >= 200 ? 0.03 : 0.05) for r in rows)
okB2 = all(abs(r.sr1 - 1) < (r.z >= 300 ? 0.05 : 0.10) for r in rows)
okB3 = all(r.dvm < 0.02 for r in rows)
@printf("B1 CDM growth %s | B2 baryon response %s | B3 mean streaming %s\n", okB1 ? "PASS" : "FAIL", okB2 ? "PASS" : "FAIL", okB3 ? "PASS" : "FAIL")
