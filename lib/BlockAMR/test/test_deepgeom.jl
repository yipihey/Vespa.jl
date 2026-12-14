# test_deepgeom.jl — W-geometry (L29 NJ 256): block geometry, prolongation / restriction and hydro fluxes stay EXACT to level 30 (and 31).
# A chain of nested 4³-block regions (each level refines the central 2³ blocks of the one above, margin one block), levels 0..Lmax.
# (1) block_geometry_exact == integer origin / 2^l (the old single-Float32 gfr is lossy above level 27; gfr + gfl is exact);
# (2) a LINEAR field survives restriction and ghost prolongation exactly at levels 28–30;
# (3) the hydro W-cycle (C/F fluxes + reflux) of levels l0..l0+2 is BIT-identical at l0 = 28 and l0 = 3 (the update depends on cell
#     data and λ only: any loss of geometry exactness in tables / C/F registry would break it).
using Test, Printf
const BA = BlockAMR

function _dg_hier(Lmax; B = 8, nb = 32)
    BA.set_memory_mode!(:device)
    hier = AMRHierarchy(; nbase = (nb, nb, nb), B, ng = 2, backend = :cpu, T = Float32, nsp = 0, gamma = 5 / 3, cfl = 0.3, Lcap = Lmax)
    init_base_level!(hier)
    for l in 1:Lmax
        plev = hier.levels[l]; Pp = Int(plev.P[1]); half = 8                      # parents: central 2³ blocks (origins P/2-8, P/2)
        lo = Pp ÷ 2 - half; hi = Pp ÷ 2 + half
        lo = lo; parents = [s for s in plev.live if all(d -> lo <= plev.meta[s].origin[d] < hi, 1:3)]
        lev = BA.ensure_level!(hier, l)
        for p in parents, oz in (0, B ÷ 2), oy in (0, B ÷ 2), ox in (0, B ÷ 2)
            add_block!(hier, l, p, (ox, oy, oz); sync = false)
        end
        BA.sync_live!(lev)
    end
    for l in 0:Lmax
        build_level_tables!(hier, l); l >= 1 && build_cf_register!(hier, l)
    end
    return hier
end

# relative cell-centre position (units of a level-l0 cell, from the box centre) of local cell (i, j, k) incl. ghosts of block slot s
function _dg_x(lev, s, l0, i, j, k)
    m = lev.meta[s]; ng = lev.ng; sc = exp2(lev.l - l0)
    ntuple(d -> (Float64(Int128(m.origin[d])) + (d == 1 ? i : d == 2 ? j : k) - ng + 0.5 - Float64(lev.P[d]) / 2) / sc, 3)
end
function _dg_fill!(hier, l0, f; fields = (:D, :S1, :S2, :S3, :Tau, :Ge))
    for (il, lev) in enumerate(hier.levels)
        isempty(lev.live) && continue
        nd = lev.nd; ng = lev.ng; arrs = Dict(k => Array(getfield(lev, k)) for k in fields)
        for s in lev.live, k in 0:nd-1, j in 0:nd-1, i in 0:nd-1
            idx = (Int(s) - 1) * lev.stride + (k * nd + j) * nd + i + 1
            x = _dg_x(lev, s, l0, i, j, k); v = f(x)
            for (kk, a) in arrs; a[idx] = eltype(a)(v[kk]); end
        end
        for (kk, a) in arrs; copyto!(getfield(lev, kk), a); end
    end
end
_dg_active(lev, a) = (out = Float32[]; B = lev.B; ng = lev.ng; nd = lev.nd;
    for s in lev.live, k in 0:B-1, j in 0:B-1, i in 0:B-1; push!(out, Float32(a[(Int(s) - 1) * lev.stride + ((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1])); end; out)

@testset "deep levels (28–30): exact geometry, prolongation / restriction, C/F hydro ≡ shallow [cpu]" begin
    Lmax = 30
    hd = _dg_hier(Lmax)
    @testset "block geometry exact to level 30" begin
        nlossy = 0
        for l in 26:30
            lev = hd.levels[l + 1]; gi0, gfr = BA.block_geometry_exact(lev); hi0, hfr = Array.(BA.block_geometry(lev))
            for s in lev.live, d in 1:3
                o = lev.meta[s].origin[d]; ex = Float64(o) / exp2(l)               # origin in top cells (exact: o < 2^53)
                @test Float64(gi0[3 * (Int(s) - 1) + d]) + gfr[3 * (Int(s) - 1) + d] == ex
                Float64(hi0[3 * (Int(s) - 1) + d]) + Float64(hfr[3 * (Int(s) - 1) + d]) != ex && (nlossy += 1)
            end
        end
        @test nlossy > 0                                                              # the pre-fix single-Float32 position IS lossy at l ≥ 28
        for l in 26:27                                                                 # … and exact below
            lev = hd.levels[l + 1]; hi0, hfr = Array.(BA.block_geometry(lev))
            @test all(Float64(hi0[3 * (Int(s) - 1) + d]) + Float64(hfr[3 * (Int(s) - 1) + d]) == Float64(lev.meta[s].origin[d]) / exp2(l) for s in lev.live, d in 1:3)
        end
    end
    @testset "linear field: restriction and ghost prolongation exact at levels 28–30" begin
        lin(x) = (r = 100.0 + 0.25 * (x[1] + 2x[2] - x[3]); (D = r, S1 = 0.0, S2 = 0.0, S3 = 0.0, Tau = 1.5, Ge = 1.5))
        _dg_fill!(hd, 28, lin)
        for l in (30, 29)                                                              # restriction: parent interior = mean of its 8 children = the analytic centre value
            lev = hd.levels[l + 1]; plev = hd.levels[l]
            BA.restrict_level!(hd, l)
            Dp = Array(plev.D); cov = BA._cov_mask!(hd, l - 1) |> Array
            err = 0.0; n = 0
            for s in plev.live, k in 0:7, j in 0:7, i in 0:7
                idx = (Int(s) - 1) * plev.stride + ((k + 2) * plev.nd + (j + 2)) * plev.nd + (i + 2) + 1
                cov[idx] == 0x00 && continue                                            # covered cell: value = restricted children
                x = _dg_x(plev, s, 28, i + 2, j + 2, k + 2); err = max(err, abs(Float64(Dp[idx]) - (100.0 + 0.25 * (x[1] + 2x[2] - x[3])))); n += 1
            end
            @test n > 0
            @test err <= 1e-5
        end
        _dg_fill!(hd, 28, lin)
        for l in (29, 30)                                                              # ghost prolongation: zero the ghost shell outside sibling coverage, refill from the parent
            lev = hd.levels[l + 1]; D0 = Array(lev.D); ref = copy(D0); nd = lev.nd; ng = lev.ng
            for s in lev.live, k in 0:nd-1, j in 0:nd-1, i in 0:nd-1
                (ng <= i < nd - ng && ng <= j < nd - ng && ng <= k < nd - ng) && continue
                D0[(Int(s) - 1) * lev.stride + (k * nd + j) * nd + i + 1] = 0.0f0
            end
            copyto!(lev.D, D0); fill_ghosts!(hd, l; θ = 0, buf = :R)
            D1 = Array(lev.D); err = 0.0; nbad = 0
            for s in lev.live, k in 0:nd-1, j in 0:nd-1, i in 0:nd-1
                (ng <= i < nd - ng && ng <= j < nd - ng && ng <= k < nd - ng) && continue
                idx = (Int(s) - 1) * lev.stride + (k * nd + j) * nd + i + 1
                err = max(err, abs(Float64(D1[idx]) - Float64(ref[idx])))
            end
            @test err <= 1e-4                                                          # linear data, limited-linear prolongation: exact up to f32 rounding of 100 + O(1)
        end
    end
    @testset "hydro W-cycle of levels l0..l0+2 is bit-identical at l0 = 28 and l0 = 3" begin
        pulse(x) = (r = 1.0 + 0.4 * exp(-(x[1]^2 + x[2]^2 + x[3]^2) / 18); (D = r, S1 = 0.2 * r, S2 = 0.1 * r * sin(x[1] / 3), S3 = 0.0,
                    Tau = 1.5 + 0.2 * r * (0.04 + 0.01 * sin(x[1] / 3)^2) / 1 * 0.5 + 0.1, Ge = 1.5 * r^(5 / 3)))
        res = Dict{Int,Any}()
        for l0 in (28, 3)
            h = l0 == 28 ? hd : _dg_hier(5)
            _dg_fill!(h, l0, pulse)
            for _ in 1:2; advance_level_w!(h, l0, 0.2f0); end
            res[l0] = [_dg_active(h.levels[l + 1], Array(getfield(h.levels[l + 1], f))) for l in l0:l0 + 2, f in (:D, :S1, :Tau, :Ge)]
        end
        @test all(isfinite, vcat(res[28]...))
        @test res[28] == res[3]
        @test maximum(abs, res[28][1, 1] .- 1.0f0) > 0                                 # the pulse really evolved
    end
end

# ── Float32 gravitational potential on a deep nest ───────────────────────────────────────────────────────────────────────────────
# Isothermal sphere with core, ρ = K/(r²+r_c²) (code: ∇²φ = ρ, K = 1 ⇒ φ ≈ ln r: the absolute |φ| at the core is ~ |ln r_c| ≈ 18–22 while one level-l cell
# sees only δφ ≈ dx/r: the cancellation that limits the Float32 force).  For each level l the production block-sparse MG solve (Float32 φ, Dirichlet ring
# prolonged from the parent's φ) runs with the parent φ taken from the Float64 chain, and is compared with a Float64 CG solve of the SAME discrete problem
# (same ring: trilinear 3/4–1/4 of the parent; same 7-point operator): relative force error ‖g32−g64‖₂/‖g64‖₂ of the central-difference acceleration on the
# inner 24³ cells.  The proposed fix (φ stored RELATIVE to a per-level offset c_l = the parent's φ at the child centre, one Float64 scalar per level; the force
# needs gradients only) is emulated by subtracting c_l from the parent array before the solve.
_pp_idx(i, j, k) = (k + 16) * 1024 + (j + 16) * 32 + (i + 16) + 1            # rel cell ∈ [-16,16)³ → 1..32768
_pp_in(i, j, k) = -16 <= i < 16 && -16 <= j < 16 && -16 <= k < 16

# trilinear ring/parent value at CHILD relative cell (i,j,k) (child ghost cell centres), parent arrays on [-16,16)³ in parent cells
function _pp_ring(P, i, j, k)
    u = ntuple(d -> ((i, j, k)[d] + 0.5) / 2 - 0.5, 3)
    f = floor.(Int, u); fr = u .- f; acc = 0.0
    for c in 0:1, b in 0:1, a in 0:1
        ii = f[1] + a; jj = f[2] + b; kk = f[3] + c
        acc += (a == 0 ? 1 - fr[1] : fr[1]) * (b == 0 ? 1 - fr[2] : fr[2]) * (c == 0 ? 1 - fr[3] : fr[3]) * (_pp_in(ii, jj, kk) ? P[_pp_idx(ii, jj, kk)] : 0.0)
    end
    return acc
end
# Float64 CG solve of  (Σ_nb φ − 6φ) = dx²ρ  on the 32³ cube with the trilinear-parent Dirichlet ring
function _pp_ref(Pparent, ρ, dx)
    n = 32; b = zeros(n^3); x = zeros(n^3)
    for k in -16:15, j in -16:15, i in -16:15
        r = dx^2 * ρ[_pp_idx(i, j, k)]
        for (di, dj, dk) in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
            _pp_in(i + di, j + dj, k + dk) || (r -= _pp_ring(Pparent, i + di, j + dj, k + dk))
        end
        b[_pp_idx(i, j, k)] = r
    end
    function Aop(v)                                  # −(Σ_nb φ − 6φ)  (SPD), Dirichlet-0 outside
        out = similar(v)
        for k in -16:15, j in -16:15, i in -16:15
            s = 6 * v[_pp_idx(i, j, k)]
            for (di, dj, dk) in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
                _pp_in(i + di, j + dj, k + dk) && (s -= v[_pp_idx(i + di, j + dj, k + dk)])
            end
            out[_pp_idx(i, j, k)] = s
        end
        return out
    end
    rr = -b; p = copy(rr); rs = sum(abs2, rr); x .= 0
    for it in 1:2000
        Ap = Aop(p); α = rs / sum(p .* Ap)
        x .+= α .* p; rr .-= α .* Ap
        rsn = sum(abs2, rr); sqrt(rsn) < 1e-13 * sqrt(sum(abs2, b)) && break
        p .= rr .+ (rsn / rs) .* p; rs = rsn
    end
    return x
end
function _pp_accel(φ)                                # central-difference g_x, g_y, g_z on the inner 24³ (units 1/dx)
    out = Float64[]
    for k in -12:11, j in -12:11, i in -12:11
        push!(out, (φ[_pp_idx(i + 1, j, k)] - φ[_pp_idx(i - 1, j, k)]) / 2, (φ[_pp_idx(i, j + 1, k)] - φ[_pp_idx(i, j - 1, k)]) / 2,
                   (φ[_pp_idx(i, j, k + 1)] - φ[_pp_idx(i, j, k - 1)]) / 2)
    end
    return out
end
function _pp_put!(lev, vals::Function)            # write vals(i,j,k)(relative cell, Float64) into EVERY cell (ghosts included) of the live blocks
    φ = Array(lev.phi); nd = lev.nd; ng = lev.ng
    for s in lev.live
        m = lev.meta[s]
        for k in 0:nd-1, j in 0:nd-1, i in 0:nd-1
            rel = ntuple(d -> Int(Int128(m.origin[d]) + (d == 1 ? i : d == 2 ? j : k) - ng - Int128(lev.P[d]) ÷ 2), 3)
            φ[(Int(s) - 1) * lev.stride + (k * nd + j) * nd + i + 1] = Float32(vals(rel...))
        end
    end
    copyto!(lev.phi, φ)
end
function _pp_get(lev)                              # interior φ of the live blocks as a rel-indexed Float64 array
    φ = Array(lev.phi); out = zeros(32768); nd = lev.nd; ng = lev.ng; B = lev.B
    for s in lev.live
        m = lev.meta[s]
        for k in 0:B-1, j in 0:B-1, i in 0:B-1
            rel = ntuple(d -> Int(Int128(m.origin[d]) + (d == 1 ? i : d == 2 ? j : k) - Int128(lev.P[d]) ÷ 2), 3)
            out[_pp_idx(rel...)] = Float64(φ[(Int(s) - 1) * lev.stride + ((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1])
        end
    end
    return out
end

@testset "Float32 φ on a deep nest: relative force error per level vs a Float64 solve, plain vs per-level φ offset [cpu]" begin
    Lmax = 30; nb = 32
    BA.set_mgsolver!(:sparse)
    table = Dict{Int,Any}()
    for rc_cells in (16, 256)
        rc = rc_cells * exp2(-33)                                   # core radius [box units] = rc_cells × dx(level 28)
        dx(l) = 1 / (nb * exp2(l))
        ρf(l, i, j, k) = 1.0 / (((i + 0.5)^2 + (j + 0.5)^2 + (k + 0.5)^2) * dx(l)^2 + rc^2)
        φ64 = Dict{Int,Vector{Float64}}()
        φ64[0] = [log(sqrt(((i + 0.5)^2 + (j + 0.5)^2 + (k + 0.5)^2)) * dx(0)) for k in -16:15 for j in -16:15 for i in -16:15]
        g64 = Dict{Int,Vector{Float64}}()
        for l in 1:Lmax
            ρ = [ρf(l, i, j, k) for k in -16:15 for j in -16:15 for i in -16:15]
            φ64[l] = _pp_ref(φ64[l - 1], ρ, dx(l)); g64[l] = _pp_accel(φ64[l])
        end
        res = Dict{Symbol,Vector{Float64}}()
        frames = Dict{Symbol,Vector{Float64}}()
        # :plain  — BAM_PHI_OFFSET off, absolute stored φ (the pre-M3a behaviour)
        # :given  — frames c_l = parent's absolute φ at the child centre (Float64) set explicitly
        # :ensure — frames chosen by phi_off_ensure! (parent's stored φ at the first live block's centre) at the level's first solve
        for mode in (:plain, :given, :ensure)
            BA.set_phi_offset!(mode !== :plain)
            hier = _dg_hier(Lmax)
            errs = zeros(Lmax); cs = zeros(Lmax)
            for l in 1:Lmax
                lev = hier.levels[l + 1]; plev = hier.levels[l]
                cp = BA.phi_offset(plev)
                if mode === :given
                    BA.phi_off_restore!(lev, _pp_ring(φ64[l - 1], 0, 0, 0), true)
                elseif mode === :ensure
                    BA.phi_off_restore!(lev, 0.0, false)
                else
                    BA.phi_off_restore!(lev, 0.0, true)
                end
                BA.encode_from_host!(lev, let n = lev.cap * lev.stride, hD = zeros(n)
                    for s in lev.live
                        m = lev.meta[s]
                        for k in 0:lev.B-1, j in 0:lev.B-1, i in 0:lev.B-1
                            rel = ntuple(d -> Int(Int128(m.origin[d]) + (d == 1 ? i : d == 2 ? j : k) - Int128(lev.P[d]) ÷ 2), 3)
                            hD[(Int(s) - 1) * lev.stride + ((k + lev.ng) * lev.nd + (j + lev.ng)) * lev.nd + (i + lev.ng) + 1] = ρf(l, rel...)
                        end
                    end; hD end, zeros(lev.cap * lev.stride), zeros(lev.cap * lev.stride), zeros(lev.cap * lev.stride),
                    ones(lev.cap * lev.stride), ones(lev.cap * lev.stride))
                fill!(lev.phi, 0.0f0)
                _pp_put!(plev, (i, j, k) -> _pp_in(i, j, k) ? φ64[l - 1][_pp_idx(i, j, k)] - cp : 0.0)   # parent STORED φ = absolute − its frame
                BA.solve_gravity_level_mg!(hier, l; source_coef = 1.0, ncycle = 12)
                φ32 = _pp_get(lev)
                errs[l] = sqrt(sum(abs2, _pp_accel(φ32 .+ 0.0) .- g64[l])) / sqrt(sum(abs2, g64[l]))
                cs[l] = BA.phi_offset(lev)
                # the parent for the next level must hold ITS stored φ in its own frame: re-put the solved φ64 chain (the Float32 solve is the object
                # under test per level; the chain input is the exact Float64 parent, as in the M2 measurement)
            end
            res[mode] = errs; frames[mode] = cs
        end
        BA.set_phi_offset!(false)
        table[rc_cells] = (; res, frames)
        @info "φ Float32 relative force error, core radius = $rc_cells dx(L28)" table = join([@sprintf("L%d: plain %.1e | offset(given) %.1e | offset(ensure) %.1e", l, res[:plain][l], res[:given][l], res[:ensure][l]) for l in (1, 10, 20:30...)], "\n  ")
        @test all(isfinite, vcat(values(res)...))
        @test all(res[:given][24:30] .<= 1e-5)                          # acceptance: offset force error ≤1e-5 at L24–30
        @test all(res[:given] .<= 1e-5)
        @test all(res[:ensure] .<= 1e-4)                                # automatically chosen frame (first-block sample) is nearly as good
        @test all(res[:given][l] <= max(res[:plain][l] * 1.01, 6e-6) for l in 1:Lmax)   # never worse than plain beyond the Float32 noise floor (~2–3e-6)
        @test all(res[:given][l] < res[:plain][l] for l in 1:Lmax if res[:plain][l] > 6e-6)      # strictly better wherever plain is above the noise
        rc_cells == 256 && @test res[:plain][30] > 1e-2                 # the problem is real (plain Float32 fails at L30 for the 256-cell core)
        @test all(frames[:plain] .== 0.0)                               # OFF: the frames stay 0 (Δ ≡ 0, plain kernels)
    end
    global _PP_TABLE = table
end
