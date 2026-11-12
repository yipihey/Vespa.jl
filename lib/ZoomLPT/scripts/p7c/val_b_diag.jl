# P7d diagnosis of B3: is the 3-4 % gas-minus-CDM velocity excess a property of the drag integrator, the boundary, or of the reference?
# Reports for the central 24^3 cube: gas mean velocity relative to the (static) frame, CDM cube-mean velocity u_c, and the float64 drag law integrated (a) in the frame
# (target = static-frame photon velocity) and (b) for the relative velocity assuming the CDM cube moves with the frame (the B3 reference).
#   P7C_INFLOW=0 switches the inflow state off (all faces zero-gradient).
include(joinpath(@__DIR__, "setup_zoom.jl"))
S = build_gaszoom(joinpath(P7C, "ics", "twofluid_b1big_z1000_L12.h5"); B = 8, coarsen = 1, dlna = 0.01)
(; gs, ics, gc, N, hz) = S
get(ENV, "P7C_INFLOW", "1") == "0" && (gs.inflow = fill(false, 6))
nin = 24; lo = N ÷ 2 - nin ÷ 2 + 1; rng = lo:lo+nin-1; nv(x) = sqrt(sum(abs2, x))
function means()
    D = reshape(level0_field(S.hier, :D), N, N, N)[rng, rng, rng]; vx = [reshape(level0_field(S.hier, f), N, N, N)[rng, rng, rng] for f in (:S1, :S2, :S3)]
    px = [Float64.(BlockAMR.to_host(getfield(hz.parts, f))) for f in (:px, :py, :pz)]; pv = [Float64.(BlockAMR.to_host(getfield(hz.parts, f))) for f in (:vx, :vy, :vz)]
    inb = trues(length(px[1])); for d in 1:3; ci = floor.(Int, px[d] .* N) .+ 1; inb .&= (ci .>= first(rng)) .& (ci .<= last(rng)); end
    vg = collect(BlockAMR.gas_kms(gc, gs.a, ntuple(d -> sum(vx[d]) / sum(D), 3))); uc = collect(BlockAMR.gas_kms(gc, gs.a, ntuple(d -> mean(pv[d][inb]), 3)))
    vg, uc
end
mutable struct Ode2; a::Float64; v::Vector{Float64}; xe::Float64; end
function mk(v0) Ode2(gs.a, copy(v0), BlockAMR.gas_xe(gc, gs.outside)) end
function adv!(o, a)
    xe0 = o.xe; xe1 = BlockAMR.gas_xe(gc, gs.outside); la0 = log(o.a); la1 = log(a); n = max(1, ceil(Int, (la1 - la0) / 2e-4)); h = (la1 - la0) / n; la = la0; vv = o.v
    f(l, vv) = (aa = exp(l); xe = xe0 + (xe1 - xe0) * (l - la0) / (la1 - la0); g = BlockAMR.gas_drag_over_H(gc, aa, xe); t = drag_target(ics, aa); [-vv[d] - g * (vv[d] - t[d]) for d in 1:3])
    for _ in 1:n
        k1 = f(la, vv); k2 = f(la + h/2, vv .+ h/2 .* k1); k3 = f(la + h/2, vv .+ h/2 .* k2); k4 = f(la + h, vv .+ h .* k3)
        vv = vv .+ h/6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4); la += h
    end
    o.a = a; o.v = vv; o.xe = xe1; vv
end
vg0, uc0 = means(); of = mk(vg0); orl = mk(vg0 .- uc0)
@printf("inflow=%s  z0: gas(frame)=%s  u_c=%s\n", get(ENV, "P7C_INFLOW", "1"), string(round.(vg0; digits = 3)), string(round.(uc0; digits = 3)))
println("   z  |v_gas-frame| |ODE frame| diff | |u_c| | |gas-cdm| |ODE rel| diff | diff_rel after removing u_c from frame-ODE")
for z in [900, 800, 700, 600, 500, 300, 100]
    gaszoom_run!(gs, 1 / (1 + z)); vg, uc = means(); f_ = adv!(of, gs.a); r_ = adv!(orl, gs.a)
    @printf("%5d  %8.3f %8.3f %8.3f | %7.3f | %8.3f %8.3f %8.3f | %8.3f\n", z, nv(vg), nv(f_), nv(vg .- f_), nv(uc), nv(vg .- uc), nv(r_), nv((vg .- uc) .- r_), nv((vg .- uc) .- (f_ .- uc)))
end
