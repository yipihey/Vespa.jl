# P7d item 2 (REDUCED): the two-fluid path with 2 static AMR levels in the central region, gas + chemistry + drag, z = 1000 -> 100, compared with the same run without AMR.
# NOT the full table path: no z = 1000 radiation-aware ZoomLPT table exists yet (P8 owns the law fits), so Phi_ext / hole / shell / frame force are not exercised here.
#   julia -t 8 --project=../p3_blockamr val_d_amr.jl
# FROZEN CHECKS (before running):
#   D1 gas mean velocity relative to the CDM of the central cube vs the drag law (same reference as B3) : < 2 % |v0|   (with AMR)
#   D2 gas mass conservation incl. boundary fluxes: |M(t) - M0 - int(F_in - F_out) dt| / M0 < 1e-3 (F from the boundary state and the edge cells)
#   D3 AMR vs no-AMR at z = 100: rms(delta_c), rms(delta_b) of the central cube differ < 3 %, gas-CDM mean velocity differ < 2 % |v0|
#   D4 CDM centre of mass: <x_com> within 0.2 cell of the frame centre and <p> (mass mean CDM velocity) within 1 km/s of the no-AMR run  (static frame: P6c's <p'>, C5 analogue)
#   D5 no coarse particles in refined blocks: not applicable (one mass tier in these ICs); reported as such.
include(joinpath(@__DIR__, "setup_zoom.jl"))
icspath = joinpath(P7C, "ics", "twofluid_b1big_z1000_L12.h5")
zout = [700.0, 400.0, 200.0, 100.0]
function run_case(amr)
    S = build_gaszoom(icspath; B = 8, coarsen = 1, dlna = 0.01, amr = amr)
    (; gs, gc, N, fb, fc, hz, hier) = S
    nin = 24; lo = N ÷ 2 - nin ÷ 2 + 1; rng = lo:lo+nin-1; nv(x) = sqrt(sum(abs2, x))
    M0 = sum(level0_field(hier, :D)); Mflux = 0.0
    out = NamedTuple[]
    bcb(gs) = (b = hier.levels[1].tabs[:gasbc]; (Float64.(BlockAMR.to_host(b.v)), b.flags))
    function cb(g)           # boundary mass flux of this step (code units: rho v_n (1/N)^2 dtau per boundary cell), edge cells for outflow
        dτ = g.log[end].dtau; (bv, fl) = bcb(g); D = reshape(level0_field(hier, :D), N, N, N); S1 = reshape(level0_field(hier, :S1), N, N, N)
        S2 = reshape(level0_field(hier, :S2), N, N, N); S3 = reshape(level0_field(hier, :S3), N, N, N); A = (1 / N)^2
        f = 0.0
        for (ax, Sx, v) in ((1, S1, bv[2]), (2, S2, bv[3]), (3, S3, bv[4]))
            inlo = v > 0; inhi = v < 0
            sl(A_, i) = ax == 1 ? A_[i, :, :] : ax == 2 ? A_[:, i, :] : A_[:, :, i]
            # lo face: net inflow = +rho v (inflow state) ; outflow value from the edge cell (v<0 leaves through lo)
            f += inlo ? bv[1] * v * N^2 * A : -sum(sl(Sx, 1)) * A          # lo face: gas entering is +S_x
            f += inhi ? bv[1] * (-v) * N^2 * A : sum(sl(Sx, N)) * A        # hi face: entering when v<0
        end
        Mflux += f * dτ
    end
    t0 = time()
    for z in zout
        gaszoom_run!(gs, 1 / (1 + z); callback = cb)
        D = reshape(level0_field(hier, :D), N, N, N); rho = reshape(Float64.(BlockAMR.to_host(hz.rho)), N, N, N)
        M = sum(D); mres = abs(M - M0 - Mflux) / M0
        δc = rho[rng, rng, rng] ./ fc .- 1; δb = D[rng, rng, rng] ./ fb .- 1
        px = [Float64.(BlockAMR.to_host(getfield(hz.parts, f))) for f in (:px, :py, :pz)]; pv = [Float64.(BlockAMR.to_host(getfield(hz.parts, f))) for f in (:vx, :vy, :vz)]
        com = [mean(px[d]) - 0.5 for d in 1:3] .* N                  # cells (the lattice is centred on the box centre + 0 by construction)
        up = BlockAMR.gas_kms(gc, gs.a, ntuple(d -> mean(pv[d]), 3))
        vx = [reshape(level0_field(hier, f), N, N, N)[rng, rng, rng] for f in (:S1, :S2, :S3)]; Dc = D[rng, rng, rng]
        vg = BlockAMR.gas_kms(gc, gs.a, ntuple(d -> sum(vx[d]) / sum(Dc), 3))
        inb = trues(length(px[1])); for d in 1:3; ci = floor.(Int, px[d] .* N) .+ 1; inb .&= (ci .>= first(rng)) .& (ci .<= last(rng)); end
        vc = BlockAMR.gas_kms(gc, gs.a, ntuple(d -> mean(pv[d][inb]), 3))
        nb = [length(hier.levels[l+1].live) for l in 0:length(hier.levels)-1]
        @printf("[amr=%d] z=%5.0f  mass resid %.2e | rms dc %.4e db %.4e | |vg-vc| %.3f | com %s cells, <v_cdm> %s | blocks %s | %.0fs steps %d\n", amr, z, mres, std(δc), std(δb), nv(collect(vg) .- collect(vc)),
                string(round.(com; digits = 3)), string(round.(collect(up); digits = 3)), string(nb), time() - t0, gs.nstep)
        push!(out, (z = z, mres = mres, rc = std(δc), rb = std(δb), vrel = collect(vg) .- collect(vc), com = com, up = collect(up)))
    end
    out, S.ics.frame["v_bc"]
end
base, vb = run_case(0); amr, _ = run_case(2)
nv(x) = sqrt(sum(abs2, x))
println("--- comparison AMR(2 levels) vs none"); ok = true
for (b, a) in zip(base, amr)
    d3 = max(abs(a.rc / b.rc - 1), abs(a.rb / b.rb - 1)); dv = nv(a.vrel .- b.vrel) / nv(vb); dp = nv(a.up .- b.up)
    @printf("z=%5.0f  d(rms) %.2e  d(v_rel)/|v0| %.2e  d<v_cdm> %.3f km/s  mass resid base %.1e amr %.1e\n", a.z, d3, dv, dp, b.mres, a.mres)
    global ok &= d3 < 0.03 && dv < 0.02 && dp < 1.0 && a.mres < 1e-3 && b.mres < 1e-3 && maximum(abs.(a.com)) < 0.2
end
@printf("D1-D4 %s ; D5 n/a (single mass tier)\n", ok ? "PASS" : "FAIL")
