# deepzoom-ics/2 (compact particle format, IC_fast4 §7 #8): round trips v1/v2, the streamed writer ≡ hybrid_particles + write, lean views,
# the chunk reader, fallbacks, and the run17.jl usage pattern.  CPU, seconds.
using Test, LinearAlgebra, HDF5, Random
import ZoomLPT
const ZI = ZoomLPT

function _ics2_law()
    a = collect(range(0.01, 1.0; length=60)); D = a .^ 1.3
    W = vcat(D', (D .^ 2)'); dW = vcat((1.3 .* a .^ 0.3)', (2 .* D .* 1.3 .* a .^ 0.3)')
    aE = collect(range(0.01, 1.0; length=50))
    d = Dict{String,Any}("a" => a, "D" => D, "W" => W, "dWda" => dW, "dDda" => dW[1, :], "aE" => aE, "E" => sqrt.(0.3 ./ aE .^ 3 .+ 0.7), "ncomp" => 1, "nord" => 2, "order2" => 1,
                         "kref" => 1.0, "scale" => 1.0, "Omega_c" => 0.25, "Omega_b" => 0.05, "species" => "c", "kband" => [1.0, 2.0], "err" => 0.0, "err_dg" => 0.0,
                         "Bk" => [1.0, 2.0], "B" => ones(2, 1))
    return ZI.LawTime(d)
end
_h5ds(p) = h5open(h -> Dict(k => read(h[k]) for k in keys(h)), p, "r")

@testset "deepzoom-ics/2" begin
    old = (ZI.DZ2_CHUNK[], ZI._TCHUNK[]); ZI.DZ2_CHUNK[] = 3000; ZI._TCHUNK[] = 500       # many blocks, threaded paths
    try
        for (lmax, lawsel) in ((48, :legacy), (20, :law))
            L = 100.0; dxf = L / 2.0^lmax
            sp = ZI.DeepZoomSpec(; name="s", descriptor="x", target=(; centre=(39.55, 33.5, 16.31)), levelmax=lmax, deepdisp_above=100, n_amr=3, amr_footprint=false, ext_validity_check=false)
            R_N = 30dxf; R_T = 2R_N
            lay = ZI.deep_zoom_layout(sp, R_N, 1.1R_T)
            Random.seed!(11); rl = Dict{Tuple,Any}()
            psi_loc = (l, st, n, o) -> get!(rl, (l, o)) do; [0.3 * (L / 2.0^l) .* randn(n[1], n[2], n[3], 3) for _ in 1:o]; end   # displacements ~0.3 own cells
            ns = ZI.nested_synthetic(; L, lmax, levelmin=7, E_f=lay.E_f, padding=lay.padding, order=2, bulk=[0.31 0.01; -0.27 0.0; 0.12 0.0], psi_local=psi_loc)
            src = ns.src; a0 = 1 / 51; law = lawsel === :law ? _ics2_law() : nothing
            ic = ZI.hybrid_particles(src, R_T; a0, Omega_m=0.31, law)
            n = length(ic.V); levs = sort(unique(ic.level))
            @test n > 10_000 && length(levs) >= 3
            dir = mktempdir(); p1 = joinpath(dir, "v1.h5"); p2 = joinpath(dir, "v2.h5"); p2s = joinpath(dir, "v2s.h5")
            at = Dict("R_T" => R_T, "R_N" => R_N, "levelmax" => lmax)
            ZI.write_deep_zoom_ics(p1, ic; attrs=at, origin=ns.origin)
            ZI.write_deep_zoom_ics(p2, ic; attrs=at, origin=ns.origin, format=2)
            ws = ZI.write_deep_zoom_ics_streamed(p2s, src, R_T; a0, Omega_m=0.31, law, attrs=at, origin=ns.origin)
            @test ZI.deep_zoom_ics_format(p1) == "deepzoom-ics/1" && ZI.deep_zoom_ics_format(p2) == "deepzoom-ics/2"
            # streamed writer ≡ hybrid_particles + v2 write: identical datasets, the same frame quantities, the returned level / counts
            d2 = _h5ds(p2); d2s = _h5ds(p2s)
            @test keys(d2) == keys(d2s) && all(d2[k] == d2s[k] for k in keys(d2))
            @test ws.n == n && ws.level == UInt8.(ic.level) && ws.x_c0_rel == ic.x_c0_rel && ws.p_f0 == ic.p_f0 && ws.mean_psi == ic.mean_psi && ws.x_c0 == ic.x_c0
            @test ws.qrel_mode == "lattice" && ws.V_mode == "level" && ws.qidx_type == Int16 && isapprox(ws.sumV, sum(ic.V); rtol=1e-13)
            @test ws.level_count == [count(==(l), ic.level) for l in levs]
            # file size: 31 B/particle + O(1)
            @info "file bytes/particle" v1 = filesize(p1) / n v2 = filesize(p2) / n
            @test filesize(p2) < 31.5n + 100_000 && filesize(p1) > 100n
            # v1 still exact
            r1 = ZI.read_deep_zoom_ics(p1)
            @test r1.xrel == ic.xrel && r1.prel == ic.prel && r1.p == ic.p && r1.q == ic.qrel && r1.V == ic.V && r1.level == ic.level && r1.format == "deepzoom-ics/1"
            # v2 eager: exact fields
            r2 = ZI.read_deep_zoom_ics(p2)
            @test r2.q == ic.qrel                                           # lattice qrel, bit for bit
            @test r2.V == ic.V && r2.level == ic.level && r2.x_c0 == ic.x_c0 && r2.x_c0_rel == ic.x_c0_rel && r2.p_f0 == ic.p_f0 && r2.mean_psi == ic.mean_psi
            @test r2.RT == R_T && r2.RN == R_N && r2.a_start == ic.a_start && r2.q_c == ic.q_ref && r2.origin == r1.origin && keys(r2) ⊇ keys(r1)
            # Float32 tolerances: |Δxrel| ≤ ½ulp32(|xrel − qrel|) + ½ulp64(|xrel|), |Δprel| ≤ ½ulp32(|prel|)
            disp = abs.(ic.xrel .- ic.qrel)
            ex = abs.(r2.xrel .- ic.xrel)
            @test all(ex .<= eps(Float32) / 2 .* disp .+ eps(Float64) .* abs.(ic.xrel) .+ floatmin(Float64))
            @test maximum(ex) <= ws.dxq_err_max * (1 + 1e-12) && maximum(ex) > 0
            @test all(abs.(r2.prel .- ic.prel) .<= eps(Float32) / 2 .* abs.(ic.prel))
            @test r2.p == r2.prel .+ ic.p_f0 && all(abs.(r2.p .- ic.p) .<= eps(Float32) / 2 .* abs.(ic.prel) .+ eps(Float64) .* abs.(ic.p))
            @test r2.x == r2.xrel .+ ic.x_c0
            # per level in its own cells (the displacement is ~0.3 cell): ≪ 1e-6 cell; the Float32-xrel alternative would be |xrel|·2^-24
            @info "v2 Float32 error ($lawsel, level $lmax)" ws.dxq_err_cells ws.prel_relerr_max maximum(abs.(ic.xrel)) * eps(Float32) / 2 / dxf
            @test maximum(ws.dxq_err_cells) < 1e-7
            # lean: lazy exact views equal the eager arrays, no Float64 per-particle storage
            rl_ = ZI.read_deep_zoom_ics(p2; lean=true)
            @test rl_.xrel isa ZI.DZPos && rl_.q isa ZI.DZQrel && rl_.V isa ZI.DZVol && rl_.prel isa Matrix{Float32} && rl_.level isa Vector{UInt8}
            @test rl_.xrel == r2.xrel && rl_.q == r2.q && rl_.V == r2.V && rl_.x == r2.x && rl_.p == r2.p && Float64.(rl_.prel) == r2.prel && Int.(rl_.level) == r2.level
            @test Base.summarysize((rl_.xrel, rl_.prel, rl_.V, rl_.q, rl_.x, rl_.p)) < 31n + 100_000
            r1l = ZI.read_deep_zoom_ics(p1; lean=true)
            @test r1l.x === nothing && r1l.p === nothing && r1l.xrel == ic.xrel && r1l.q == ic.qrel
            # chunk reader (v1 and v2) = eager
            for (pth, ref) in ((p1, r1), (p2, r2))
                seen = 0
                ZI.deep_zoom_ics_chunks(pth; chunk=4096) do r, b
                    @test b.xrel == ref.xrel[:, r] && b.prel == ref.prel[:, r] && b.q == ref.q[:, r] && b.V == ref.V[r] && b.level == ref.level[r]
                    seen += length(r)
                end
                @test seen == n
            end
            # --- run17.jl usage pattern on the lean read (what HybridZoom / set_tiers! / set_lattice_hole! / the script do with the fields)
            ic2 = rl_; Lb = 7.0; xq0 = [1e-3, -2e-3, 5e-4]; RCORE = 5dxf
            @test length(ic2.V) == n
            xq = ic2.xrel .+ xq0
            @test xq == r2.xrel .+ xq0                                            # HybridZoom(x_rel): the same Float64 as the eager v2 read
            v = ic2.prel ./ Lb; @test v isa Matrix{Float64} && v == r2.prel ./ Lb
            @test Float32.(ic2.V ./ Lb^3) == Float32.(ic.V ./ Lb^3)                 # masses: identical to v1
            @test ic2.V .^ (1 / 3) == ic.V .^ (1 / 3)                              # set_tiers!(block)
            @test vec(sqrt.(sum(abs2, ic2.q; dims=1))) == vec(sqrt.(sum(abs2, ic.qrel; dims=1)))     # coreidx selection
            @test Float32.(ic2.q) == Float32.(ic.qrel)                             # QREL32 / set_lattice_hole! (Float32(qrel/L + 1/2))
            @test [Float32(ic2.q[c, j] / Lb + 0.5) for c in 1:3, j in 1:n] == [Float32(ic.qrel[c, j] / Lb + 0.5) for c in 1:3, j in 1:n]
            w0 = ic2.V ./ sum(ic2.V); @test w0 == ic.V ./ sum(ic.V)
            # identity <p'>: the Float64 set has <p'> = 0 to roundoff; the Float32 prel carries the mean of its rounding errors (≤ ½ulp32 of |prel|, the
            # same as HybridZoom's own Float32 velocity store, which rounds p_rel/L to Float32 anyway)
            dmean = norm(ic2.prel * w0 .- ic.prel * w0)
            @test dmean <= eps(Float32) / 2 * maximum(abs.(ic.prel))
            @info "identity <p'>/|p_f| (v1 Float64 vs v2 Float32 prel)" norm(ic.prel * w0) / norm(ic.p_f0) norm(ic2.prel * w0) / norm(ic.p_f0) sqrt(sum(abs2, ic.prel) / n) / norm(ic.p_f0)
            x32 = Float32.(r2.xrel); @test vec(sum(x32 .* ic2.V'; dims=2)) == vec(sum(x32 .* ic.V'; dims=2))
            ps = joinpath(dir, "snap.h5"); h5open(ps, "w") do h; h["V"] = collect(ic2.V); end
            @test h5read(ps, "V") == ic.V
        end
        # --- fallbacks: qrel off the lattice -> Float64 qrel; V not constant per level -> Float64 V (both exact)
        L = 100.0; lmax = 20; dxf = L / 2.0^lmax
        sp = ZI.DeepZoomSpec(; name="s", descriptor="x", target=(; centre=(39.55, 33.5, 16.31)), levelmax=lmax, n_amr=3, amr_footprint=false, ext_validity_check=false)
        lay = ZI.deep_zoom_layout(sp, 30dxf, 66dxf)
        ns = ZI.nested_synthetic(; L, lmax, levelmin=7, E_f=lay.E_f, padding=lay.padding, order=2, bulk=zeros(3, 2))
        ic = ZI.hybrid_particles(ns.src, 60dxf; a0=0.02, Omega_m=0.31)
        icb = merge(ic, (; qrel=ic.qrel .+ 1e-3dxf .* randn(size(ic.qrel)), V=ic.V .* (1 .+ 1e-9 .* rand(length(ic.V)))))
        pb = joinpath(mktempdir(), "fb.h5"); ZI.write_deep_zoom_ics(pb, icb; origin=ns.origin, format=2)
        rb = ZI.read_deep_zoom_ics(pb)
        @test h5open(h -> (read(attributes(h)["qrel_mode"]), read(attributes(h)["V_mode"])), pb) == ("float64", "float64")
        @test rb.q == icb.qrel && rb.V == icb.V && rb.level == icb.level && maximum(abs.(rb.xrel .- icb.xrel)) < 1e-6dxf
        rbl = ZI.read_deep_zoom_ics(pb; lean=true); @test rbl.xrel == rb.xrel && rbl.V == rb.V
        # without origin and box length: Float64 qrel (dx unknown), still a valid v2 file
        pn = joinpath(mktempdir(), "no.h5"); ZI.write_deep_zoom_ics(pn, ic; format=2)
        @test ZI.read_deep_zoom_ics(pn).q == ic.qrel
        # the box length alone (no exact origin): the assemblers then used the Float64 q_ref -> here the origin WAS used, so the lattice
        # check either passes bit for bit or falls back; both read back exactly
        pl = joinpath(mktempdir(), "bl.h5"); ZI.write_deep_zoom_ics(pl, ic; format=2, boxlength=L)
        @test ZI.read_deep_zoom_ics(pl).q == ic.qrel
    finally
        ZI.DZ2_CHUNK[], ZI._TCHUNK[] = old
    end
end
