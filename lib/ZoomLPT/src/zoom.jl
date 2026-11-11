# zoom.jl — WP-E of ADR-0007: the zoom driver (isolated PM in the moving frame x′ = x − x_c(D)),
# the oracle control, and the periodic far-field remainder.
#
# Pieces
#   ZoomRun(table, particles; mesh, Ωm, mode = :lpt | :oracle, oracle_source, lmin_far, kernel, ...)
#   run!(zr, a_list), positions(zr), momenta(zr), accel_physical(zr)
#   ParentRecord          — in-memory parent N-body snapshots (+ forces) for the oracle
#   far_coeffs_periodic   — inner direct sum + periodic-FFT remainder -> a_lm   (reusable; also WP-D)
#   frame_force, frame_momentum — the fictitious-frame terms (derivation below)
#
# FRAME ALGEBRA.  x′ = x − x_c(D(a)),  p′ = p − p_f,  p_f = a³E (dD/da) dx_c/dD  (so p′ = a³E dx′/da).
# PMSim kicks  dp/da = (3/2)Ωm g/(a²E).  Growth ODE ⇒ d/da[a³E D′] = (3/2)Ωm D/(a²E), hence
#   dp_f/da = (3/2)Ωm D/(a²E) dx_c/dD + a³E (D′)² d²x_c/dD²
# and the extra acceleration that makes p′ obey the same kick law is
#   g_frame = −(a²E/((3/2)Ωm)) dp_f/da = −[ D dx_c/dD + a⁵E²(D′)²/((3/2)Ωm) d²x_c/dD² ].
# (Zel'dovich x_c = q + Dψ̄: g_frame = −Dψ̄, exactly minus the linear uniform force.)
#
# MESH PHASE.  The zoom mesh is in x′; the parent mesh is fixed in x.  CIC forces depend on the
# position relative to the mesh, so by default (`mesh_phase = :aligned`) the zoom mesh origin is
# x′_origin(a) = k₀h − x_c(a) with integer k₀ (re-centred in whole cells): the zoom nodes then sit exactly on
# the parent's nodes at all times.  `:frame` keeps the mesh fixed in x′ (phase drifts with x_c).

# ------------------------------------------------------------------------------------------------
# growth memo
# ------------------------------------------------------------------------------------------------
struct GrowthMemo
    Ωm::Float64
    D1::Float64
    cache::Dict{Float64,NTuple{2,Float64}}
end
GrowthMemo(Ωm) = GrowthMemo(Float64(Ωm), _growth_raw(1.0, Ωm)[1], Dict{Float64,NTuple{2,Float64}}())
"(D(a), dD/da)"
function growth_at(g::GrowthMemo, a)
    get!(g.cache, Float64(a)) do
        D, Dp = _growth_raw(a, g.Ωm)
        (D / g.D1, Dp / (a * g.D1))
    end
end

"p_frame and g_frame at (a; D, dx_c/dD, d²x_c/dD²) — see the header derivation."
function frame_momentum(a, Ωm, dxc, dDda)
    return a^3 * pm_E(a, Ωm) * dDda .* dxc
end
function frame_force(a, Ωm, D, dDda, dxc, ddxc)
    E = pm_E(a, Ωm)
    return -(D .* dxc .+ (a^5 * E^2 * dDda^2 / (1.5 * Ωm)) .* ddxc)
end

_zl_minimg(d, L) = d - L * round(d / L)

# ------------------------------------------------------------------------------------------------
# threaded CIC deposit onto a fresh mesh (used for parent snapshots and S elements)
# ------------------------------------------------------------------------------------------------
function _zl_deposit_all(x, V, o, h, N::NTuple{3,Int}, periodic, margin)
    n = size(x, 2); nc = _nchunks(n); rngs = _chunks(n, nc)
    bufs = [zeros(N) for _ in 1:nc]; bad = zeros(Int, nc)
    _pfor(1:nc) do c
        bad[c] = _cic_deposit!(bufs[c], x, V, rngs[c], o, 1 / h, N, periodic, margin)
    end
    rho = bufs[1]
    for c in 2:nc; rho .+= bufs[c]; end
    return rho, sum(bad)
end

# 6-point Lagrange weights at fractional offset t ∈ [0,1) for nodes −2..3
@inline function _zl_lag6(t)
    return ntuple(6) do k
        xk = k - 3; num = 1.0; den = 1.0
        for m in -2:3
            m == xk && continue
            num *= (t - m); den *= (xk - m)
        end
        num / den
    end
end

"Tensor 6-point Lagrange interpolation of F (node n ↔ F[n−ilo+1]) at positions u (3×m, units of h from the node-0 origin)."
function _zl_interp6(F::Array{Float64,3}, ilo::NTuple{3,Int}, u::AbstractMatrix)
    m = size(u, 2); out = zeros(m)
    _pfor(_chunks(m, max(1, min(Threads.nthreads(), cld(m, 500))))) do rg
        for j in rg
            i0 = ntuple(c -> floor(Int, u[c, j]), 3)
            wx = _zl_lag6(u[1, j] - i0[1]); wy = _zl_lag6(u[2, j] - i0[2]); wz = _zl_lag6(u[3, j] - i0[3])
            s = 0.0
            @inbounds for kz in 1:6
                kk = i0[3] + kz - 3 - ilo[3] + 1
                for ky in 1:6
                    jj = i0[2] + ky - 3 - ilo[2] + 1
                    ws = wy[ky] * wz[kz]
                    for kx in 1:6
                        ii = i0[1] + kx - 3 - ilo[1] + 1
                        s += wx[kx] * ws * F[ii, jj, kk]
                    end
                end
            end
            out[j] = s
        end
    end
    return out
end

# ------------------------------------------------------------------------------------------------
# far_coeffs_periodic
# ------------------------------------------------------------------------------------------------
"""
    far_coeffs_periodic(x_F, w_F, x_c; L, N_mesh, R_out, t_out, lmax,
                        R_S = nothing, t_S = 0.0, R_proj = R_out - t_out/2 - 2h, nθ, nφ) -> a (length (lmax+1)²)

Interior multipole coefficients about `x_c` of the potential of the far elements (positions `x_F`
3×n absolute, weights `w_F` = V·(1−W_S); periodic box `L`), for evaluation inside |x−x_c| < R_proj:
- inner: min-image elements with r = |x−x_c| inside the Eulerian taper T(r) = `taper_weight(r; R_out, t_out)`
  are summed directly (`interior_coeffs`, exact 1/r);
- remainder: weights w(1−T) are CIC-deposited on a periodic `N_mesh`³ mesh (h = L/N_mesh) and the *uniform complement*
  ρ_u = (1−W(r))(1−T(r)) [W = `taper_weight(r; R_S, t_S)`; W=0 if `R_S` is `nothing`] is subtracted; the periodic
  continuous −1/k² solve (k=0 dropped) is sampled on the sphere r = R_proj (6-pt Lagrange) and projected (`project_sphere`).
The uniform part of the inner set has only an l=0 term about x_c and is dropped (l ≥ 1 only is meaningful).
NOT included: the periodic *images* of the compact inner set (they are a smooth tide of relative size
~(R/L)³ and a uniform term D/(3V_box) from its dipole); `ZoomRun(far_method=:mesh)` includes them.
(WP-D implements the same for the table; to be de-duplicated.)
"""
function far_coeffs_periodic(x_F::AbstractMatrix, w_F::AbstractVector, x_c::AbstractVector;
                             L::Real, N_mesh::Int, R_out::Real, t_out::Real, lmax::Int,
                             R_S = nothing, t_S::Real = 0.0, R_proj = nothing,
                             nθ::Int = 2lmax + 2, nφ::Int = 4lmax + 4)
    h = L / N_mesh
    R_proj === nothing && (R_proj = R_out - t_out / 2 - 2h)
    n = size(x_F, 2)
    d = Matrix{Float64}(undef, 3, n)
    for j in 1:n, c in 1:3
        d[c, j] = _zl_minimg(x_F[c, j] - x_c[c], L)
    end
    r = [sqrt(d[1, j]^2 + d[2, j]^2 + d[3, j]^2) for j in 1:n]
    T = [taper_weight(r[j]; R = R_out, t = t_out) for j in 1:n]
    inn = findall(>(0), T)
    a_in = interior_coeffs(d[:, inn], w_F[inn] .* T[inn]; lmax)
    # remainder on the periodic mesh
    N3 = (N_mesh, N_mesh, N_mesh)
    xw = Matrix{Float64}(undef, 3, n)
    for j in 1:n, c in 1:3
        xw[c, j] = x_c[c] + d[c, j]
    end
    rem_ = findall(<(1), T)
    rho, bad = _zl_deposit_all(xw[:, rem_], w_F[rem_] .* (1 .- T[rem_]), (0.0, 0.0, 0.0), h, N3, true, 0)
    # uniform complement, 3³ sub-samples per CIC cell (the cell of node i spans [(i−3/2)h, (i−1/2)h])
    ns = 3
    for k in 1:N_mesh, j in 1:N_mesh, i in 1:N_mesh
        s = 0.0
        for kk in 1:ns, jj in 1:ns, ii in 1:ns
            px = (i - 1.5 + (ii - 0.5) / ns) * h - x_c[1]; py = (j - 1.5 + (jj - 0.5) / ns) * h - x_c[2]
            pz = (k - 1.5 + (kk - 0.5) / ns) * h - x_c[3]
            rr = sqrt(_zl_minimg(px, L)^2 + _zl_minimg(py, L)^2 + _zl_minimg(pz, L)^2)
            Wv = R_S === nothing ? 0.0 : taper_weight(rr; R = R_S, t = t_S)
            s += (1 - Wv) * (1 - taper_weight(rr; R = R_out, t = t_out))
        end
        rho[i, j, k] -= s / ns^3
    end
    pp = PeriodicPoisson(N3, h, 0.0, FFTW.ESTIMATE, false)
    Φg = zeros(N_mesh + 4, N_mesh + 4, N_mesh + 4)
    solve!(pp, Φg, rho)
    Xs, _ = sphere_quadrature(R_proj, nθ, nφ)
    # local cube of nodes around the sphere
    lo = ntuple(c -> floor(Int, (x_c[c] - R_proj) / h) - 3, 3)
    hi = ntuple(c -> floor(Int, (x_c[c] + R_proj) / h) + 4, 3)
    F = zeros(hi[1] - lo[1] + 1, hi[2] - lo[2] + 1, hi[3] - lo[3] + 1)
    for k in lo[3]:hi[3], j in lo[2]:hi[2], i in lo[1]:hi[1]
        F[i-lo[1]+1, j-lo[2]+1, k-lo[3]+1] = pp.φ[mod(i, N_mesh)+1, mod(j, N_mesh)+1, mod(k, N_mesh)+1]
    end
    u = Matrix{Float64}(undef, 3, size(Xs, 2))
    for j in axes(Xs, 2), c in 1:3
        u[c, j] = (x_c[c] + Xs[c, j]) / h
    end
    vals = _zl_interp6(F, lo, u)
    a_rem = project_sphere(reshape(vals, nθ, nφ), R_proj; lmax)
    return a_in .+ a_rem
end

# ------------------------------------------------------------------------------------------------
# parent record (oracle source)
# ------------------------------------------------------------------------------------------------
"""
    ParentRecord(q, V, L)

In-memory parent N-body snapshots, one per force-evaluation scale factor: `record!(rec, sim)` stores
`sim.x` and `sim.acc` (call after `compute_accel!` at the start and in the `run!` callback); `rec(a)` returns the
positions at scale factor `a` (exact match within 1e-12).  `q` are the Lagrangian positions (3×n_p), `V` the weights.
"""
mutable struct ParentRecord
    q::Matrix{Float64}
    V::Vector{Float64}
    L::Float64
    a::Vector{Float64}
    X::Vector{Matrix{Float64}}
    G::Vector{Matrix{Float64}}
end
ParentRecord(q, V, L) = ParentRecord(Matrix{Float64}(q), Vector{Float64}(V), Float64(L), Float64[], Matrix{Float64}[], Matrix{Float64}[])
function record!(rec::ParentRecord, sim::PMSim)
    push!(rec.a, sim.a); push!(rec.X, copy(sim.x)); push!(rec.G, copy(sim.acc))
    return rec
end
function _find(rec::ParentRecord, a)
    for (i, ai) in enumerate(rec.a)
        abs(ai - a) <= 1e-12 * a && return i
    end
    error("ParentRecord: no snapshot at a = $a (recorded: $(rec.a[1])…$(rec.a[end]), $(length(rec.a)) steps); the zoom must use the parent's step list")
end
(rec::ParentRecord)(a) = rec.X[_find(rec, a)]

"Indices of zone-N particles (Lagrangian |q − q_c| < R_N, minimum image in box L)."
function select_zoneN(q::AbstractMatrix, q_c::AbstractVector, R_N::Real, L::Real)
    return [j for j in axes(q, 2) if sqrt(sum(c -> _zl_minimg(q[c, j] - q_c[c], L)^2, 1:3)) < R_N]
end

# ------------------------------------------------------------------------------------------------
# ZoomRun
# ------------------------------------------------------------------------------------------------
mutable struct ZoomRun
    table::ZoomTable
    mode::Symbol
    Ωm::Float64
    sim::PMSim
    growth::GrowthMemo
    ftab::ChebTable                 # 9 × N_t: x_c, dx_c/dD, d²x_c/dD²
    atab::Union{Nothing,ChebTable}  # alm(D) (LPT mode)
    lmin_far::Int
    lmax_far::Int
    box::Union{Nothing,Float64}
    mesh_phase::Symbol
    far_method::Symbol
    R_S::Float64; R_N::Float64; taper_t::Float64
    q_c::Vector{Float64}
    # per-evaluation state
    a_cur::Float64
    xc::Vector{Float64}
    pf::Vector{Float64}
    gff::Vector{Float64}
    alm::Vector{Float64}
    xS::Matrix{Float64}             # frame positions of S elements (3×nS)
    VS::Vector{Float64}             # their weights V·W
    # LPT shell
    shell_q::Matrix{Float64}; shell_V::Vector{Float64}; shell_W::Vector{Float64}
    shell_psi::Vector{Matrix{Float64}}
    # oracle
    rec::Union{Nothing,ParentRecord}
    idxN::Vector{Int}; idxS::Vector{Int}; W_all::Vector{Float64}
    per::Any; iso::Any; pad::Int; Np::Int
    proj_pad::Float64; R_out::Float64; t_out::Float64
    kernel::Symbol
    parent::Bool                    # integrate in parent coordinates (no fictitious force)
    gen::Any                        # generator-style far-field parameters (far_method = :generator)
    gen_img::Any                    # (L, V, l_max, image_mesh, assign_order) for the N∪S image correction
    s_lpt::Bool; far_tab::Bool; far_on_mesh::Bool
    ns_images::Bool                 # add the periodic images of N∪S (generator-style) to the :generator far field
    diag::Dict{Symbol,Any}
end

_g_frame_state(zr::ZoomRun, a) = begin
    D, dDda = growth_at(zr.growth, a)
    y = zeros(9); eval!(y, zr.ftab, D)
    (D, dDda, y[1:3], y[4:6], y[7:9])
end

"""
    ZoomRun(table::ZoomTable, particles; mesh, Ωm, mode = :lpt, oracle_source = nothing, lmin_far = 1,
            kernel = :spectral_matched, box = nothing, ...)

`particles = (x, p, V, a)`: the zone-N particles in the PARENT frame (3×n positions, canonical momenta
p = a²dx/dt of `PMSim`, weights V, scale factor `a`).  `mesh = (N = nodes per side, h = spacing)`; h must be the parent's.
`mode = :lpt`: zone S from `table.shell` (x_S(D) = q + Σ Dⁿψₙ, weights V·W_S with W_S = `taper_weight(|q−q_c|; R_S, taper_t)`
unless `shell_weighted = true`; default true for tables from `generate_table`, whose shell V already contains W_S) and the far field from the Chebyshev table `table.alm` (l ≥ `lmin_far`).
`mode = :oracle`: zone S and the far field from the parent run `oracle_source::ParentRecord` at each step (`far_method`
`:mesh` = parent periodic potential minus the isolated potential of N∪S on the same mesh, projected on a sphere —
exact on the mesh; `:direct` = inner direct sum + periodic remainder, `far_coeffs_periodic`).
Keywords: `mesh_phase = :aligned|:frame`, `lmax_far` (default table.l_max / 24 in oracle), `taper_t` (default
`table.taper_t` if present else 4h), `kernel_Mfac` (matched-kernel grid M = Mfac·N, default 8), `box` (parent L; wraps output),
`proj_pad` (projection sphere radius = max|x′_N| + proj_pad·h).
"""
function ZoomRun(table::ZoomTable, particles; mesh, Ωm::Real, mode::Symbol = :lpt, oracle_source = nothing,
                 lmin_far::Int = 1, kernel::Symbol = :spectral_matched, box = nothing,
                 mesh_phase::Symbol = :aligned, far_method::Symbol = :mesh, lmax_far = nothing,
                 frame_mode::Symbol = :parent, ns_images = nothing, s_source = nothing, far_source = nothing,
                 far_on_mesh::Bool = false, deconvolve::Bool = false, image_mesh::Int = 48, mesh_factor::Int = 2, image_correction::Bool = true,
                 taper_t = nothing, kernel_Mfac::Int = 8, shell_weighted = nothing,
                 proj_pad::Real = 1.0, R_out = nothing, t_out = nothing, pad::Int = 4,
                 fft_flags = FFTW.ESTIMATE)
    mode in (:lpt, :oracle) || error("mode must be :lpt or :oracle")
    mesh_phase in (:aligned, :frame) || error("mesh_phase")
    far_method in (:mesh, :direct, :generator) || error("far_method")
    frame_mode in (:parent, :frame) || error("frame_mode must be :parent or :frame")
    parent = frame_mode === :parent
    s_lpt = s_source === nothing ? mode === :lpt : s_source === :lpt
    far_tab = far_source === nothing ? mode === :lpt : far_source === :table
    use_orc = (!s_lpt) || (!far_tab)
    N = Int(mesh.N); h = Float64(mesh.h)
    tt = taper_t !== nothing ? Float64(taper_t) : (hasproperty(table, :taper_t) ? Float64(getproperty(table, :taper_t)) : 4h)
    box === nothing && haskey(table.cosmology, "box_size") && (box = Float64(table.cosmology["box_size"]))
    box === nothing && haskey(table.cosmology, "boxsize") && (box = Float64(table.cosmology["boxsize"]))
    L = box === nothing ? nothing : Float64(box)
    gm = GrowthMemo(Ωm)
    ftab = ChebTable(vcat(table.x_c, table.dx_c_dD, table.frame_accel), table.D[1], table.D[end]; var = :D)
    lmax_t = table.l_max
    lmf = lmax_far === nothing ? (far_tab ? lmax_t : 24) : Int(lmax_far)
    atab = far_tab ? ChebTable(table.alm, table.D[1], table.D[end]; var = :D) : nothing
    if far_tab && lmf > lmax_t
        lmf = lmax_t
    end
    x = Matrix{Float64}(particles.x); p = Matrix{Float64}(particles.p)
    V = Vector{Float64}(particles.V); a0 = Float64(particles.a)
    D0, dD0 = growth_at(gm, a0)
    y0 = zeros(9); eval!(y0, ftab, D0)
    xc0 = y0[1:3]; dxc0 = y0[4:6]
    pf0 = parent ? zeros(3) : frame_momentum(a0, Ωm, dxc0, dD0)
    xp = similar(x); pp = similar(p)
    for j in axes(x, 2), c in 1:3
        d = x[c, j] - xc0[c]
        L !== nothing && (d = _zl_minimg(d, L))
        xp[c, j] = parent ? xc0[c] + d : d; pp[c, j] = p[c, j] - pf0[c]
    end
    R_S = table.R_S; R_N = table.R_N; q_c = copy(table.q_c)
    # mesh kernel size
    Nfar = 0
    oracle = oracle_source
    per = nothing; iso = nothing; Np = 0
    idxN = Int[]; idxS = Int[]; W_all = Float64[]
    if use_orc
        oracle isa ParentRecord || error("oracle mode needs oracle_source::ParentRecord")
        L === nothing && (L = oracle.L)
        abs(L - oracle.L) < 1e-9 * L || error("box mismatch")
        Np = round(Int, L / h); abs(Np * h - L) < 1e-9 * L || error("oracle: h must divide the box (L/h = $(L / h))")
        s = [sqrt(sum(c -> _zl_minimg(oracle.q[c, j] - q_c[c], L)^2, 1:3)) for j in axes(oracle.q, 2)]
        W_all = [taper_weight(sj; R = R_S, t = tt) for sj in s]
        idxN = findall(<(R_N), s)
        length(idxN) == size(x, 2) || error("oracle: particles has $(size(x, 2)) zone-N particles but the lattice has $(length(idxN)) with |q−q_c| < R_N")
        idxS = [j for j in eachindex(s) if s[j] >= R_N && W_all[j] > 0]
        Nfar = Np + 2pad
    end
    gen = nothing
    if use_orc && !far_tab && far_method === :generator
        Ro = R_out === nothing ? 0.4L : Float64(R_out); to = t_out === nothing ? 0.05L : Float64(t_out)
        zs = zone_split(Np, L; q_c, R_N, R_S, t = tt, offset = 1.0)
        length(zs.idxN) == length(idxN) || error("zone_split and driver disagree on zone N")
        sF = zs.s[zs.idxF]
        Tout = [taper_weight(sj; R = Ro, t = to) for sj in sF]
        win = zs.wF .* Tout; wrm = zs.wF .* (1 .- Tout)
        ii = findall(>(0), win); ir = findall(>(0), wrm)
        gen = (zs = zs, L = L, Np = Np, h = h, l_max = lmf, R_out = Ro, t_out = to, R_proj = 0.0, mesh_factor = mesh_factor,
               deconv = false, assign_order = 4, image_correction = image_correction, image_mesh = image_mesh,
               inner_idx = ii, inner_w = win[ii], rem_idx = ir, rem_w = wrm[ir])
    end
    ns_img = ns_images === nothing ? far_tab : Bool(ns_images)
    gen_img = (L = L === nothing ? 0.0 : L, V = h^3, l_max = lmf, image_mesh = image_mesh, assign_order = 4)
    Mk = kernel === :spectral_matched ? _good_size(kernel_Mfac * max(N, Nfar)) : 0
    if use_orc && !far_tab && far_method === :mesh
        per = PeriodicPoisson((Np, Np, Np), h, 0.0, fft_flags, deconvolve)
        iso = IsolatedPoisson(Nfar, h, 0.0, fft_flags, deconvolve; kernel, kernel_M = Mk)
    end
    org0 = parent ? ntuple(c -> round(Int, xc0[c] / h - (N - 1) / 2) * h, 3) : mesh_phase === :aligned ? ntuple(c -> round(Int, xc0[c] / h - (N - 1) / 2) * h - xc0[c], 3) :
                                     ntuple(_ -> -(N - 1) / 2 * h, 3)
    zr = ZoomRun(table, mode, Float64(Ωm), PMSim(; mode = :isolated, N, h, origin = org0, Ωm, x = xp, p = pp, V, a = a0,
                    kernel, kernel_M = Mk, fft_flags, deconvolve),
                 gm, ftab, atab, lmin_far, lmf, L, mesh_phase, far_method, R_S, R_N, tt, q_c,
                 a0, copy(xc0), pf0, zeros(3), zeros((lmf + 1)^2), zeros(3, 0), Float64[],
                 table.shell.q, table.shell.V, Float64[], vcat([table.shell.psi1, table.shell.psi2], table.shell.psi_higher),
                 oracle, idxN, idxS, W_all, per, iso, pad, Np, Float64(proj_pad),
                 R_out === nothing ? 0.5 * (L === nothing ? 0.0 : L) : Float64(R_out),
                 t_out === nothing ? 4h : Float64(t_out), kernel, parent, gen, gen_img, s_lpt, far_tab, far_on_mesh, ns_img, Dict{Symbol,Any}())
    if s_lpt
        n = length(table.shell.V)
        sw = shell_weighted === nothing ? haskey(table.provenance, "generator") : Bool(shell_weighted)  # generate_table stores V·W_S
        zr.shell_W = sw ? ones(n) :
            [taper_weight(sqrt(sum(c -> (L === nothing ? table.shell.q[c, j] - q_c[c] : _zl_minimg(table.shell.q[c, j] - q_c[c], L))^2, 1:3));
                          R = R_S, t = tt) for j in 1:n]
    end
    sim = zr.sim
    sim.pre! = (s_, a) -> _prepare!(zr, a)
    far_on_mesh && (sim.post! = (s_, a) -> _far_on_mesh!(zr, a))
    sim.extra_source! = (rho, a) -> _extra_source!(zr, rho, a)
    sim.extra_accel! = (acc, xx, a) -> _extra_accel!(zr, acc, xx, a)
    sim.ball = parent ? (center = (a -> zr.xc), R = R_S, t = tt) : (center = (0.0, 0.0, 0.0), R = R_S, t = tt)
    return zr
end

# --- per-evaluation preparation: frame state, mesh origin, S elements, (oracle) far coefficients
function _prepare!(zr::ZoomRun, a)
    sim = zr.sim; h = sim.h; N = sim.N[1]
    D, dDda, xc, dxc, ddxc = _g_frame_state(zr, a)
    zr.a_cur = a; zr.xc = xc
    zr.pf = zr.parent ? zeros(3) : frame_momentum(a, zr.Ωm, dxc, dDda)
    zr.gff = zr.parent ? zeros(3) : frame_force(a, zr.Ωm, D, dDda, dxc, ddxc)
    zr.parent ? (sim.origin = ntuple(c -> round(Int, xc[c] / h - (N - 1) / 2) * h, 3)) :
    sim.origin = zr.mesh_phase === :aligned ?
        ntuple(c -> round(Int, xc[c] / h - (N - 1) / 2) * h - xc[c], 3) : ntuple(_ -> -(N - 1) / 2 * h, 3)
    L = zr.box
    Xp = zr.s_lpt && zr.far_tab ? nothing : zr.rec(a)
    if zr.s_lpt
        n = length(zr.shell_V)
        xS = Matrix{Float64}(undef, 3, n)
        for j in 1:n, c in 1:3
            v = zr.shell_q[c, j]
            Dn = 1.0
            for ps in zr.shell_psi
                Dn *= D; v += Dn * ps[c, j]
            end
            d = v - xc[c]
            L !== nothing && (d = _zl_minimg(d, L))
            xS[c, j] = zr.parent ? xc[c] + d : d
        end
        zr.xS = xS; zr.VS = zr.shell_V .* zr.shell_W
    else
        idx = zr.idxS
        xS = Matrix{Float64}(undef, 3, length(idx))
        for (k, j) in enumerate(idx), c in 1:3
            xS[c, k] = zr.parent ? xc[c] + _zl_minimg(Xp[c, j] - xc[c], L) : _zl_minimg(Xp[c, j] - xc[c], L)
        end
        zr.xS = xS; zr.VS = zr.rec.V[idx] .* zr.W_all[idx]
    end
    if zr.far_tab
        a_vec = zeros(size(zr.table.alm, 1)); eval!(a_vec, zr.atab, D)
        zr.alm = a_vec[1:(zr.lmax_far+1)^2]
        if zr.ns_images
            xN = zr.parent ? sim.x .- xc : sim.x
            rN = maximum(sqrt(xN[1, j]^2 + xN[2, j]^2 + xN[3, j]^2) for j in 1:size(xN, 2))
            relS = zr.parent ? zr.xS .- xc : zr.xS
            rel = hcat(xN, relS); wts = vcat(ones(size(xN, 2)), zr.VS ./ sim.h^3)
            a_ns = _ns_images(zr, rel, wts, xc, rN + sim.h)
            zr.diag[:a_ns] = a_ns; zr.alm = zr.alm .+ a_ns
        end
    else
        rmax = 0.0
        for j in 1:size(sim.x, 2)
            o1 = zr.parent ? xc[1] : 0.0; o2 = zr.parent ? xc[2] : 0.0; o3 = zr.parent ? xc[3] : 0.0
            rmax = max(rmax, sqrt((sim.x[1, j] - o1)^2 + (sim.x[2, j] - o2)^2 + (sim.x[3, j] - o3)^2))
        end
        Rp = rmax + zr.proj_pad * h
        zr.diag[:Rp] = Rp
        zr.alm = zr.far_method === :mesh ? _oracle_far_mesh(zr, Xp, a, xc, Rp) :
                 zr.far_method === :generator ? _oracle_far_generator(zr, Xp, xc) : _oracle_far_direct(zr, Xp, a, xc, Rp)
    end
    return nothing
end

function _extra_source!(zr::ZoomRun, rho, a)
    sim = zr.sim; n = size(zr.xS, 2)
    n == 0 && return rho
    buf, bad = _zl_deposit_all(zr.xS, zr.VS, sim.origin, sim.h, sim.N, false, sim.margin)
    if bad > 0
        half = (sim.N[1] - 1) / 2 * sim.h
        rS = maximum(sqrt(zr.xS[1, j]^2 + zr.xS[2, j]^2 + zr.xS[3, j]^2) for j in 1:n)
        error("ZoomRun: $bad zone-S element(s) outside the isolated grid at a = $a (grid half-width $(round(half; digits = 3)) h⁻¹Mpc, " *
              "max S radius $(round(rS; digits = 3)), margin $(sim.margin) nodes): enlarge `mesh.N`")
    end
    rho .+= buf
    return rho
end

# far_on_mesh: add Σ_{l≥lmin} a_lm R_lm(x_node − x_c) to the ghosted mesh potential (nodes within r_N,max + 4h) so that the far
# force passes through the same FD gradient and CIC interpolation as the parent's.
function _far_on_mesh!(zr::ZoomRun, a)
    sim = zr.sim; N = sim.N[1]; h = sim.h; Φg = sim.Φg
    xN = zr.parent ? sim.x .- zr.xc : sim.x
    rN = maximum(sqrt(xN[1, j]^2 + xN[2, j]^2 + xN[3, j]^2) for j in 1:size(xN, 2))
    Rev = rN + 4h
    o = sim.origin; ctr = zr.parent ? zr.xc : zeros(3)
    idx = Tuple{Int,Int,Int}[]; pts = Vector{Float64}[]
    n4 = N + 4
    X = Float64[]
    for K in 1:n4, J in 1:n4, I in 1:n4
        px = o[1] + (I - 3) * h - ctr[1]; py = o[2] + (J - 3) * h - ctr[2]; pz = o[3] + (K - 3) * h - ctr[3]
        if px^2 + py^2 + pz^2 <= Rev^2
            push!(idx, (I, J, K)); append!(X, (px, py, pz))
        end
    end
    P = reshape(X, 3, :)
    lm = min(zr.lmax_far, lmax_of(zr.alm))
    φ = eval_potential(zr.alm, P; lmin = zr.lmin_far, lmax = lm)
    for (e, (I, J, K)) in enumerate(idx)
        Φg[I, J, K] += φ[e]
    end
    return nothing
end

function _extra_accel!(zr::ZoomRun, acc, x, a)
    lm = min(zr.lmax_far, lmax_of(zr.alm))
    if !zr.far_on_mesh && lm >= zr.lmin_far
        g = eval_accel(zr.alm, zr.parent ? x .- zr.xc : x; lmin = zr.lmin_far, lmax = lm)
        acc .+= g
    end
    @inbounds for j in axes(acc, 2), c in 1:3
        acc[c, j] += zr.gff[c]
    end
    return acc
end

# --- oracle far field, mesh-consistent: Φ_P(parent periodic mesh) − Φ_iso(N∪S, matched kernel) − Φ_profile
function _oracle_far_mesh(zr::ZoomRun, Xp, a, xc, Rp)
    rec = zr.rec; L = rec.L; Np = zr.Np; h = zr.sim.h; pad = zr.pad; lmax = zr.lmax_far
    wrap = similar(Xp)
    for j in axes(Xp, 2), c in 1:3
        wrap[c, j] = mod(Xp[c, j], L)
    end
    rhoP, badP = _zl_deposit_all(wrap, rec.V, (0.0, 0.0, 0.0), h, (Np, Np, Np), true, 0)
    ΦgP = zeros(Np + 4, Np + 4, Np + 4)
    solve!(zr.per, ΦgP, rhoP)
    # N ∪ S (all with W > 0), unwrapped about the frame centre
    sel = findall(>(0), zr.W_all)
    xu = Matrix{Float64}(undef, 3, length(sel))
    for (k, j) in enumerate(sel), c in 1:3
        xu[c, k] = xc[c] + _zl_minimg(Xp[c, j] - xc[c], L)
    end
    o_iso = (-pad * h, -pad * h, -pad * h)
    rho1, bad1 = _zl_deposit_all(xu, rec.V[sel] .* zr.W_all[sel], o_iso, h, (Nfar_(zr), Nfar_(zr), Nfar_(zr)), false, 1)
    bad1 > 0 && error("ZoomRun oracle: $bad1 N∪S particle(s) outside the far-field isolated mesh (pad = $pad cells); increase `pad`")
    Nf = Nfar_(zr)
    Φgi = zeros(Nf + 4, Nf + 4, Nf + 4)
    solve!(zr.iso, Φgi, rho1)
    prof = TaperProfile(zr.R_S, zr.taper_t)
    lo = ntuple(c -> floor(Int, (xc[c] - Rp) / h) - 3, 3)
    hi = ntuple(c -> floor(Int, (xc[c] + Rp) / h) + 4, 3)
    F = zeros(hi[1] - lo[1] + 1, hi[2] - lo[2] + 1, hi[3] - lo[3] + 1)
    for k in lo[3]:hi[3], j in lo[2]:hi[2], i in lo[1]:hi[1]
        ph = ΦgP[mod(i, Np)+3, mod(j, Np)+3, mod(k, Np)+3]
        ii = i + pad + 1; jj = j + pad + 1; kk = k + pad + 1
        (1 - 2 <= ii <= Nf + 2 && 1 - 2 <= jj <= Nf + 2 && 1 - 2 <= kk <= Nf + 2) ||
            error("ZoomRun oracle: projection sphere leaves the far-field isolated mesh")
        pi_ = Φgi[ii+2, jj+2, kk+2]
        r = sqrt((i * h - xc[1])^2 + (j * h - xc[2])^2 + (k * h - xc[3])^2)
        F[i-lo[1]+1, j-lo[2]+1, k-lo[3]+1] = ph - pi_ - profile_potential(prof, r)
    end
    nθ = 2lmax + 2; nφ = 4lmax + 4
    Xs, _ = sphere_quadrature(Rp, nθ, nφ)
    u = Matrix{Float64}(undef, 3, size(Xs, 2))
    for j in axes(Xs, 2), c in 1:3
        u[c, j] = (xc[c] + Xs[c, j]) / h
    end
    vals = _zl_interp6(F, lo, u)
    return project_sphere(reshape(vals, nθ, nφ), Rp; lmax)
end
Nfar_(zr::ZoomRun) = zr.iso.N

# --- oracle far field via the production generator (generator.jl): same function as the table, on PARENT positions
function _oracle_far_generator(zr::ZoomRun, Xp, xc)
    S = zr.gen; zs = S.zs; L = S.L; hm = L / (S.mesh_factor * S.Np)
    n = length(zs.idxF); Xrel = Matrix{Float64}(undef, 3, n)
    for (e, j) in enumerate(zs.idxF), c in 1:3
        Xrel[c, e] = _zl_minimg(Xp[c, j] - xc[c], L)
    end
    rmin = S.R_out - S.t_out / 2
    for e in S.rem_idx
        rmin = min(rmin, sqrt(Xrel[1, e]^2 + Xrel[2, e]^2 + Xrel[3, e]^2))
    end
    Rz = rmin - sqrt(3.0) * (S.assign_order / 2) * hm
    Rp = min(0.5 * (zs.R_S + Rz), Rz - 0.25 * (Rz - zs.R_N))
    S2 = merge(S, (R_proj = Rp,))
    alm, Rv, info = far_field_core(S2, Xrel, xc)
    zr.diag[:Rp] = Rp; zr.diag[:Rvalid] = Rv; zr.diag[:a_gen] = copy(alm)
    if zr.ns_images
        sel = findall(>(0), zr.W_all)
        rel = Matrix{Float64}(undef, 3, length(sel))
        for (k, j) in enumerate(sel), c in 1:3
            rel[c, k] = _zl_minimg(Xp[c, j] - xc[c], zr.gen.L)
        end
        a_ns = _ns_images(zr, rel, zr.W_all[sel], xc, Rp)
        zr.diag[:a_ns] = a_ns
        alm = alm .+ a_ns
    end
    return alm
end

# periodic images of the compact neutral set N∪S (weights V·W_j, minus the analytic profile W_S(r)): Φ_per,L − Φ_per,3L,
# exactly the generator's inner-set image construction (`_image_correction`) applied to b1 = N∪S.
function _ns_images(zr::ZoomRun, rel::AbstractMatrix, wts::AbstractVector, xc, Rp)
    S = zr.gen_img; L = S.L; V = S.V; lmax = S.l_max
    Xa = rel .+ (xc .+ L)
    M = S.image_mesh; hm = L / M; M3 = 3M
    rho = _assign_periodic(Xa, wts, 3L, M3, V, S.assign_order)
    c3 = xc .+ L
    prof = zeros(M3, M3, M3)
    for k in 1:M3, j in 1:M3, i in 1:M3
        r = sqrt(((i - 1) * hm - c3[1])^2 + ((j - 1) * hm - c3[2])^2 + ((k - 1) * hm - c3[3])^2)
        prof[i, j, k] = taper_weight(r; R = zr.R_S, t = zr.taper_t)
    end
    Φ3 = _poisson_periodic(rho, prof, 3L; deconv = false)
    rhoL = zeros(M, M, M); profL = zeros(M, M, M)
    for k in 1:M3, j in 1:M3, i in 1:M3
        rhoL[mod1(i, M), mod1(j, M), mod1(k, M)] += rho[i, j, k]
        profL[mod1(i, M), mod1(j, M), mod1(k, M)] += prof[i, j, k]
    end
    ΦL = _poisson_periodic(rhoL, profL, L; deconv = false)
    nθ = 2lmax + 2; nφ = 4lmax + 4
    Xs, _ = sphere_quadrature(Rp, nθ, nφ)
    Xq = Xs .+ xc
    v3 = _interp6(Φ3, Xq .+ L, 3L)
    vL = _interp6(ΦL, Xq .- L .* floor.(Xq ./ L), L)
    a = project_sphere(reshape(vL .- v3, nθ, nφ), Rp; lmax)
    IMAGE_DIPOLE_FIX[] && _add_image_dipole!(a, rel * (V .* wts), L)       # see generator.jl: tin-foil dipole field of the 3L stand-in
    return a
end

# --- oracle far field, brief-literal (CROSS-CHECK ONLY: omits the periodic images of the inner set): direct inner sum + periodic remainder of F = V(1−W) elements
function _oracle_far_direct(zr::ZoomRun, Xp, a, xc, Rp)
    rec = zr.rec; W = zr.W_all
    sel = findall(<(1), W)
    wF = rec.V[sel] .* (1 .- W[sel])
    return far_coeffs_periodic(Xp[:, sel], wF, xc; L = rec.L, N_mesh = zr.Np, R_out = zr.R_out, t_out = zr.t_out,
                               lmax = zr.lmax_far, R_S = zr.R_S, t_S = zr.taper_t, R_proj = Rp)
end

# ------------------------------------------------------------------------------------------------
# run / outputs
# ------------------------------------------------------------------------------------------------
"Run through `a_list` (ascending); `callback(zr, i)` after each step."
function run!(zr::ZoomRun, a_list; callback = nothing)
    for (i, an) in enumerate(a_list)
        an <= zr.sim.a && continue
        step!(zr.sim, an)
        callback === nothing || callback(zr, i)
    end
    return zr
end

"Zone-N positions in the parent frame (x = x′ + x_c(a)), wrapped into [0,L) when `box` is known and `wrap`."
function positions(zr::ZoomRun; wrap::Bool = true)
    x = zr.parent ? copy(zr.sim.x) : zr.sim.x .+ zr.xc
    if wrap && zr.box !== nothing
        x .= mod.(x, zr.box)
    end
    return x
end
"Canonical momenta in the parent frame, p = p′ + p_frame(a)."
momenta(zr::ZoomRun) = zr.sim.p .+ zr.pf
"Physical reduced acceleration g = −∇Φ̂ of the zone-N particles (frame force removed) at the last force evaluation."
accel_physical(zr::ZoomRun) = zr.sim.acc .- zr.gff

# ------------------------------------------------------------------------------------------------
# GPU path (Float32, CUDA): methods are provided by the package extension ZoomLPTCUDAExt (loaded by `using CUDA`).
# ------------------------------------------------------------------------------------------------
function gpu_zoom end
function gpu_compute_accel! end
function gpu_step! end
function gpu_run! end
function gpu_positions end
function gpu_momenta end
function gpu_accel end
function gpu_rel_positions end
function gpu_shell_positions end
function gpu_weights_S end
function gpu_memory_bytes end

# ------------------------------------------------------------------------------------------------
# GPU periodic multi-mass PM (T3, WP-J): CIC with per-particle volume weights V_j, periodic CUFFT -1/k^2, FD4, KDK, Float32.
# Methods in the CUDA extension.
# ------------------------------------------------------------------------------------------------
function gpu_periodic end
function gpu_periodic_step! end
function gpu_periodic_run! end
function gpu_periodic_positions end
function gpu_periodic_momenta end
function gpu_periodic_accel end
