include(joinpath(@__DIR__, "t1bc_lib.jl"))
Np=64; L=64.0
δ = gaussian_delta(Np, 1.0, 0.04, 11)
c0 = t1_case(δ; Np, L, q_c=fill(L/2,3), R_N=0.25L, w=0.16L, nsteps=1, verbose=false); c0 = merge(c0, (nsteps=0,))
println("--- start Δg (max/rms g), w=0.16 L")
for (nm, kw) in (("oracle(mesh far)", (mode=:oracle, far_method=:mesh)),
                 ("oracle(mesh far), far_on_mesh", (mode=:oracle, far_method=:mesh, zkw=(far_on_mesh=true,))),
                 ("LPT", (mode=:lpt,)),
                 ("LPT far_on_mesh", (mode=:lpt, zkw=(far_on_mesh=true,))),
                 ("LPT S + oracle far(mesh)", (mode=:lpt, far_method=:mesh, zkw=(far_source=:oracle,))),
                 ("LPT S + oracle far(mesh) far_on_mesh", (mode=:lpt, far_method=:mesh, zkw=(far_source=:oracle,far_on_mesh=true))),
                 ("oracle S + table far", (mode=:oracle, zkw=(far_source=:table,))),
                 ("oracle S + table far, far_on_mesh", (mode=:oracle, zkw=(far_source=:table,far_on_mesh=true))))
    run_zoom(c0; label=nm, kw...)
end
