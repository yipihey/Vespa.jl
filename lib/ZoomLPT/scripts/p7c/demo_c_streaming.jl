# P7c demonstration (c): baryon-CDM streaming suppresses the baryon response in the first structures.  NOT a gate.
#   julia -t 8 --project=../p3_blockamr demo_c_streaming.jl <ics.h5> <label> [vscale=1.0] [zend=20]
# Same CDM ICs, gas ICs, drag target and boundary law at every location; only the streaming amplitude differs (two locations with |v_bc| ~ 12 and 38 km/s at z=1000,
# plus a same-location control with the streaming switched off: vscale = 0).  At the 31 kpc/h cell of this uniform-grid demonstration individual minihaloes (1e5-1e7 Msun)
# are NOT resolved (that needs the AMR production run); what is measured is the baryon fraction of the most massive CDM peaks on the cell scale and the cell-scale
# baryon-to-CDM response, i.e. the filtering that the streaming imprints at the first non-linear structures.
include(joinpath(@__DIR__, "setup_zoom.jl"))
icspath = ARGS[1]; label = ARGS[2]; vscale = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 1.0; zend = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : 20.0
S = build_gaszoom(icspath; B = 8, coarsen = 1, vscale = vscale, dlna = parse(Float64, get(ENV, "P7C_DLNA", "0.01")))
(; gs, ics, gc, N, fb, fc, hz) = S
@printf("%s: target |v_bc|(z=1000) = %.2f km/s x vscale %.2f ; N=%d dx=%.4f Mpc/h\n", label, sqrt(sum(abs2, ics.frame["v_bc"])), vscale, N, S.L / N)
dx = S.L / N; c0 = N ÷ 2; rmax = 0.45 / dx                                  # analysis ball: 0.45 Mpc/h about the centre
inball = [sqrt((i - c0 - 0.5)^2 + (j - c0 - 0.5)^2 + (k - c0 - 0.5)^2) <= rmax for i in 1:N, j in 1:N, k in 1:N]
box3(A, I) = sum(A[I[1]-1:I[1]+1, I[2]-1:I[2]+1, I[3]-1:I[3]+1])
function stats()
    D = reshape(level0_field(S.hier, :D), N, N, N); rho = reshape(Float64.(BlockAMR.to_host(hz.rho)), N, N, N)
    cand = [(rho[I], Tuple(I)) for I in CartesianIndices(rho) if inball[I] && all(2 .<= Tuple(I) .<= N - 1)]
    # top-10 local maxima of the 3^3-smoothed CDM density
    sm = Dict(c[2] => box3(rho, c[2]) for c in cand); pk = sort(collect(sm); by = x -> -x[2])
    chosen = Tuple{Int,Int,Int}[]
    for (I, _) in pk
        all(maximum(abs.(I .- J)) >= 3 for J in chosen) && push!(chosen, I)
        length(chosen) >= 10 && break
    end
    ffrac = [box3(D, I) / (box3(D, I) + box3(rho, I)) for I in chosen]
    mpk = [box3(rho, I) / 27 / fc for I in chosen]                               # CDM overdensity 1+delta of the 3^3 box
    # cell-scale response: slope of 3^3-smoothed delta_b on delta_c in the ball
    δb = D ./ fb .- 1; δc = rho ./ fc .- 1
    sb = [sum(δb[I[1]-1:I[1]+1, I[2]-1:I[2]+1, I[3]-1:I[3]+1]) / 27 for I in CartesianIndices(δb) if inball[I] && all(2 .<= Tuple(I) .<= N - 1)]
    sc = [sum(δc[I[1]-1:I[1]+1, I[2]-1:I[2]+1, I[3]-1:I[3]+1]) / 27 for I in CartesianIndices(δb) if inball[I] && all(2 .<= Tuple(I) .<= N - 1)]
    slope = sum((sc .- mean(sc)) .* (sb .- mean(sb))) / sum(abs2, sc .- mean(sc))
    (; ffrac = mean(ffrac) / fb, ffmin = minimum(ffrac) / fb, mpk = mean(mpk), slope, rc = std(sc), rb = std(sb))
end
zs = [1000, 300, 100, 60, 40, 30, 25, 20]; zs = filter(z -> z >= zend && z < 1000, Float64.(zs))
@printf("   z   f_gas/f_cosmic(top10) min   <1+dc>_pk   slope(db on dc)  rms dc  rms db   steps  wall\n")
rows = NamedTuple[]; t0 = time()
for z in zs
    gaszoom_run!(gs, 1 / (1 + z))
    st = stats()
    @printf("%5.0f   %8.4f  %8.4f   %8.3f   %8.4f   %8.3e %8.3e   %d  %.0fs\n", z, st.ffrac, st.ffmin, st.mpk, st.slope, st.rc, st.rb, gs.nstep, time() - t0)
    push!(rows, merge((; z), st))
end
open(joinpath(P7C, "demo_c_$(label).tsv"), "w") do io
    println(io, join(keys(rows[1]), '\t')); for r in rows; println(io, join(values(r), '\t')); end
end
