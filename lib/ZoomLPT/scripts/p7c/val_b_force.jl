# P7d: mean gravitational acceleration of the gas vs the CDM in the central cube at z0 (isolated sphere, no table): E = <a_cdm> - <a_gas>.
include(joinpath(@__DIR__, "setup_zoom.jl"))
S = build_gaszoom(joinpath(P7C, "ics", "twofluid_b1big_z1000_L12.h5"); B = 8, coarsen = 1, dlna = 0.01)
(; gs, gc, N, hz) = S
nin = 24; lo = N ÷ 2 - nin ÷ 2 + 1; rng = lo:lo+nin-1
phi = reshape(Float64.(BlockAMR.to_host(hz.φ)), N, N, N); D = reshape(level0_field(S.hier, :D), N, N, N)
gasacc = [-(circshift(phi, -1 .* (d == 1, d == 2, d == 3)) .- circshift(phi, (d == 1, d == 2, d == 3))) .* (N / 2) for d in 1:3]
w = D[rng, rng, rng]; ag = [sum(w .* gasacc[d][rng, rng, rng]) / sum(w) for d in 1:3]
px = [Float64.(BlockAMR.to_host(getfield(hz.parts, f))) for f in (:px, :py, :pz)]; pa = [Float64.(BlockAMR.to_host(getfield(hz, f))) for f in (:ax, :ay, :az)]
inb = trues(length(px[1])); for d in 1:3; ci = floor.(Int, px[d] .* N) .+ 1; inb .&= (ci .>= first(rng)) .& (ci .<= last(rng)); end
ac = [mean(pa[d][inb]) for d in 1:3]
a0 = gs.a; a1 = a0 * exp(0.1); kf = 1.5 * hz.spec.Ωm * gc.kick(a0, a1)
conv = 100 * gc.box / a1                    # code velocity -> km/s
@printf("mean accel (code): gas %s  cdm %s\n", string(round.(ag; sigdigits = 3)), string(round.(ac; sigdigits = 3)))
@printf("velocity gained over dln a = 0.1 [km/s]: gas %s cdm %s  E(cdm-gas) %s |E| = %.3f\n", string(round.(kf .* ag .* conv; digits = 3)), string(round.(kf .* ac .* conv; digits = 3)), string(round.(kf .* (ac .- ag) .* conv; digits = 3)), sqrt(sum(abs2, kf .* (ac .- ag) .* conv)))
