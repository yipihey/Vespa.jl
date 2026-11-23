# test_levelstep.jl — ADR-0009 S10: per-level adaptive time steps (opt-in; strict 2:1 stays the reference).
#   * n == 2 everywhere (the per-level dt happens to be exactly half) reproduces the 2:1 W-cycle BIT-IDENTICALLY;
#   * variable ratios (3, 5, …) conserve mass / momentum / energy to round-off (weights ½/n, 1/n) and keep exact integer clocks;
#   * the adaptive rule (n = ceil(dt_l/own_{l+1})) picks n from the child's own CFL and stays close to the 2:1 solution (Sedov, Sod).
const BA = BlockAMR

function _ls_state(h)
    return [Array(getfield(h.levels[il], f)) for il in 1:length(h.levels) for f in (:D, :S1, :S2, :S3, :Tau, :Ge) if !isempty(h.levels[il].live)]
end

for BE in BACKENDS
@testset "levelstep: n=2 reproduces the 2:1 W-cycle bitwise [$BE]" begin
    σ = 2.0 / 64; prof = sedov(σ, 1.0, 1e-5)
    mk() = (h = tower3(; backend = BE); for l in 0:2; set_ic!(h, l, prof); end; h)
    h1 = mk(); h2 = mk()
    for _ in 1:6
        λ = BA.compute_lambda!(h1)
        advance_level_w!(h1, 0, λ)
        BA.set_levelstep!(h2; nfix = [2, 2, 2, 2])
        advance_level_w!(h2, 0, λ)
        BA.clear_levelstep!()
    end
    @test all(_ls_state(h1) .== _ls_state(h2))
end

@testset "levelstep: variable ratios conserve M, P, E to round-off [$BE]" begin
    # a uniformly drifting hot spot (nonzero momentum) crossing both C/F interfaces
    σ = 2.0 / 64
    prof = x -> (r2 = (x[1] - 0.45)^2 + (x[2] - 0.5)^2 + (x[3] - 0.5)^2;
                 (1.0 + 0.5 * exp(-r2 / (2σ^2)), 0.4, 0.0, 0.0, 0.6 + 0.8 * exp(-r2 / (2σ^2))))
    for nf in ([2, 3, 5], [2, 1, 3], [2, 5, 2])
        hier = tower3(; backend = BE)
        for l in 0:2; set_ic!(hier, l, x -> prof(x)); end
        M0, P0, _, _, E0 = total_conserved(hier)
        BA.set_levelstep!(hier; nfix = [nf[1], nf[2], nf[3], nf[3]])
        λ = 0.5f0 * BA.compute_lambda!(hier)             # fine substeps ≪ CFL even at n = 1
        nroot = 4
        for _ in 1:nroot; advance_level_w!(hier, 0, λ); end
        BA.clear_levelstep!()
        M1, P1, _, _, E1 = total_conserved(hier)
        @test abs(M1 - M0) / M0 < 3e-5
        @test abs(P1 - P0) / abs(P0) < 3e-5
        @test abs(E1 - E0) / E0 < 3e-5
        @test hier.nstep[1] == nroot
        @test hier.nstep[2] == nf[2] * nroot                 # exact integer clocks with variable ratios
        @test hier.nstep[3] == nf[2] * nf[3] * nroot
    end
end

@testset "levelstep: adaptive n from the child's own CFL; Sedov / Sod vs 2:1 [$BE]" begin
    σ = 2.0 / 64; ps = sedov(σ, 1.0, 1e-5)
    sod = x -> x[1] < 0.5 ? (1.0, 0.0, 0.0, 0.0, 1.0) : (0.125, 0.0, 0.0, 0.0, 0.1)
    for (name, prof) in (("sedov", ps), ("sod", sod))
        mk() = (h = tower3(; backend = BE); for l in 0:2; set_ic!(h, l, prof); end; h)
        h1 = mk(); h2 = mk()
        M0, _, _, _, E0 = total_conserved(h2)
        BA.set_levelstep!(h2; nmax = 16)
        # the adaptive rule at the same root dt as 2:1 (here the child's own CFL step IS ~dt/2, so n is 2, possibly 3 at CFL edges)
        for _ in 1:8
            λ = BA.compute_lambda!(h1); advance_level_w!(h1, 0, λ)
            nn = BA._child_nsub(h2, 0, λ); @test 1 <= nn <= 16
            advance_level_w!(h2, 0, λ)
        end
        M1, _, _, _, E1 = total_conserved(h2)
        @test abs(M1 - M0) / M0 < 3e-5
        @test abs(E1 - E0) / E0 < 3e-5
        d1 = Array(h1.levels[1].D); d2 = Array(h2.levels[1].D)
        @test sum(abs.(d1 .- d2)) / sum(abs.(d1)) < 0.02
        # a root step 4x below the CFL: children are CFL-free (n collapses to 1 at fine levels)
        h3 = mk(); BA.set_levelstep!(h3; nmax = 16)
        λ3 = 0.25f0 * BA.compute_lambda!(h3)
        @test BA._child_nsub(h3, 0, λ3) <= 2
        BA.clear_levelstep!()
    end
end
end # for BE
