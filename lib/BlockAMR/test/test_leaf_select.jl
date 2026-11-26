# test_leaf_select.jl — device-side ordered leaf-cell selection (snapshot writers): leaf_cells_in_box / leaf_cell_densest ≡ the host loops
# (slots in `lev.live` order, then k, j, i; covered cells skipped; strict-`>` running maximum), incl. ties and the inside/outside sphere split.
const BA = BlockAMR
for BE in BACKENDS
@testset "leaf cell selection ≡ host loops [$BE]" begin
    hier = AMRHierarchy(; nbase = (32, 32, 32), B = 8, backend = BE, cap0 = 2)
    init_base_level!(hier)
    pol = BlockRefinementPolicy(; dthresh = 1.05, nbuf = 2, every = 4, lmax = 2)
    prof = x -> (1.0 + 0.5 * exp(-sum(d -> (x[d] - 0.4)^2, 1:3) / (2 * 0.06^2)), 0.0, 0.0, 0.0, 1.0)
    set_ic!(hier, 0, prof); build_level_tables!(hier, 0)
    regrid!(hier, pol); regrid!(hier, pol)
    @test length(hier.levels) >= 3 && !isempty(hier.levels[3].live)
    Nn = 32; c = (0.4, 0.42, 0.38); r2 = 0.12^2
    for l in 0:length(hier.levels)-1
        lev = hier.levels[l + 1]; isempty(lev.live) && continue
        # quantised density with exact ties (the first maximum in visiting order must win)
        D = Array(lev.D); D .= Float32.(round.(rand(Float32, length(D)) .* 40) ./ 8 .+ 0.5); copyto!(lev.D, BA.to_device(lev.be, D, eltype(D)))
        BA.sync_block_geometry!(lev)
        cm = Array(BA._cov_mask!(hier, l)); Dsc = Array(lev.Dsc); gi0 = Array(BA._tabi(lev, :gi0)); gfr = Array(BA._tabf(lev, :gfr)); hl = 2.0^(-l); B = lev.B; ng = lev.ng; nd = lev.nd
        hw = 0.15
        ref = NTuple{4,Int}[]; best = (ρ = 0.0, s = 0, i = 0, j = 0, k = 0); bestout = best
        for sl in lev.live
            b0 = 3 * (Int(sl) - 1)
            for k in 0:B-1, j in 0:B-1, i in 0:B-1
                idx = (Int(sl) - 1) * lev.stride + ((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1; cm[idx] != 0x00 && continue
                x = (gi0[b0+1] + gfr[b0+1] + (i + 0.5) * hl) / Nn; y = (gi0[b0+2] + gfr[b0+2] + (j + 0.5) * hl) / Nn; z = (gi0[b0+3] + gfr[b0+3] + (k + 0.5) * hl) / Nn
                (abs(x - c[1]) > hw || abs(y - c[2]) > hw || abs(z - c[3]) > hw) || push!(ref, (Int(sl), i, j, k))
                ρ = Float64(D[idx]) * Float64(Dsc[Int(sl)])
                ins = (x - c[1])^2 + (y - c[2])^2 + (z - c[3])^2 <= r2
                ρ > best.ρ && ins && (best = (ρ = ρ, s = Int(sl), i = i, j = j, k = k))
                ρ > bestout.ρ && !ins && (bestout = (ρ = ρ, s = Int(sl), i = i, j = j, k = k))
            end
        end
        sel = BA.leaf_cells_in_box(hier, l, c, hw, Nn; chunk = 3)           # small chunks: chunk boundaries must not matter
        got = collect(zip(sel.slot, sel.i, sel.j, sel.k))
        @test Set(ref) ⊆ Set(got)                                           # superset (widened bound) ...
        @test issorted(findall(in(Set(ref)), got))                          # ... in the visiting order
        @test [g for g in got if g in Set(ref)] == ref
        for (ins, b) in ((true, best), (false, bestout))
            r = BA.leaf_cell_densest(hier, l, Nn, c, r2, ins; chunk = 3)
            if b.ρ == 0.0
                @test r === nothing
            else
                @test r !== nothing && r.rho == b.ρ && (r.slot, r.i, r.j, r.k) == (b.s, b.i, b.j, b.k)
            end
        end
    end
end
end
