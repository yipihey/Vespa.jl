# deepzoom.jl — ADR-0008 P5 core (pure ZoomLPT: no MUSIC process handling, that lives in scripts/p5_driver/prepare_deep_zoom.jl).
#
#   DeepZoomSpec                      the whole recipe of one embedded zoom (universe, target, region criterion, levels, dark-matter model)
#   tophat_profile / crossing_radius  the T4 local criterion r_τ on a nested source (δ̄_lin(<r) at D(z_end), first crossing below τ; R_N = r_τ)
#   deep_zoom_levels                  levelmax and MUSIC refinement-region geometry from R_N, R_T = shell_factor·R_N
#   hybrid_particles                  multi-mass particle set (every INSIDE own cell with s < R_T: fine + 2³/4³ merged shells = MUSIC levels) in the ICs
#                                     format of BlockAMR's HybridZoom, stored RELATIVE to the target;  write_deep_zoom_ics / read_deep_zoom_ics
# Conventions as everywhere: x = q + Σ Dⁿψ_n (D-time, ψ₂ with −3/7 inside), p = a³E D′ Σ n Dⁿ⁻¹ψ_n, H0 = 1, V = cell volume (Mpc/h)³.

export DeepZoomSpec, is_deep, deep_rules_check, tophat_profile, crossing_radius, deep_zoom_levels, hybrid_particles, write_deep_zoom_ics, read_deep_zoom_ics,
       deep_zoom_layout, music_patch_extents, lattice_origin, lattice_origin_position, lattice_absolute_position

"""
    DeepZoomSpec(; name, descriptor, boxlength=100, zstart=50, cosmology, transfer, wimp, levelmin=7, target, z_end=20, tau=0.4, shell_factor=2,
                   w_factor=0.64, fine_per_RN=37, levelmax=nothing, parent_level=9, filter_kc_fac=0.5, filter_n=6, l_max=24, psi_provider=:auto)

* universe: PANPHASIA `descriptor` (e.g. `"[Panph1,L9,(53,81,107),S1,CH-999,NAME]"`), `boxlength` (Mpc/h), `zstart`, `cosmology` = NamedTuple
  `(; Omega_m, Omega_L, Omega_b, H0, sigma_8, n_s)` (default Planck-like; the driver uses `ZeroRadiation = yes`), `transfer` = `""` (Eisenstein–Hu table
  from MUSIC) or the path of a `camb_file` table (CLASS / `scripts/deep_ics/make_tf.jl` WIMP table), `wimp` free text for provenance.
* target (P6a: three modes, all return the Lagrangian centre q_c; see `scripts/p6a/target_select.jl`):
    (a) `(; centre = (x,y,z))` in Mpc/h (explicit Lagrangian centre);
    (b) `(; halo = (; mass_bin = (Mlo, Mhi), z = z_target, pick = :most_massive | :most_isolated, ...))` a FoF halo of a parent PM run in the mass bin
        (two-stage, `(; halo = ..., stage2 = (; ...))`: a sub-halo selected in the zoom output of stage 1);
    (c) `(; mass = M_☉/h, select = :peak)` = the highest top-hat(R_L) linear overdensity of the parent run (a Lagrangian peak list of one);
  `z_end`, `tau` (T4 local criterion; R_N = r_τ(τ, D(z_end))), `R_N` may be forced.
  The pure ZoomLPT layer does not interpret `target`; `prepare_deep_zoom` resolves it to `qc0` before anything else.
* levels: R_T = `shell_factor`·R_N (merged shells 2³/4³ = the MUSIC levels inside R_T), zone-S width w = `w_factor`·R_T (start value; the driver grows it until the table is
  valid to D(z_end)), `levelmax` = coarsest level with `dx ≤ R_N/fine_per_RN` (unless given), `parent_level` = unigrid level of the parent run, `levelmin`.
  `n_amr`: BlockAMR refinement levels of the zoom run; the topgrid spacing is h_top = dx(levelmax − n_amr) (the AMR level n_amr then has the fine particles' cell size).
  MUSIC's fine region is sized from R_S (see `deep_zoom_layout`).
* outside filter: super-Gaussian k_c = `filter_kc_fac`·k_Nyq(levelmin), order `filter_n`.
* `psi_provider`: `:auto` (MUSIC displacements if levelmax ≤ 25, else error asking for a provider) or a function `f(ld) -> (psi1, psi2, V1, V2)`
  (see `nested_sources`).
"""
Base.@kwdef struct DeepZoomSpec
    name::String
    descriptor::String
    boxlength::Float64 = 100.0
    zstart::Float64 = 50.0
    cosmology::NamedTuple = (; Omega_m=0.3099, Omega_L=0.6901, Omega_b=0.0488, H0=67.74, sigma_8=0.8159, n_s=0.9667)
    transfer::String = ""
    wimp::String = ""
    levelmin::Int = 7
    target::NamedTuple
    z_end::Float64 = 20.0
    tau::Float64 = 0.4
    R_N::Union{Nothing,Float64} = nothing
    shell_factor::Float64 = 2.0
    w_factor::Float64 = 0.64
    fine_per_RN::Float64 = 37.0
    levelmax::Union{Nothing,Int} = nothing
    parent_level::Int = 9
    filter_kc_fac::Float64 = 0.5
    filter_n::Float64 = 6.0
    l_max::Int = 24
    psi_provider::Any = :auto       # :auto = MUSIC up to `deepdisp_above`, beyond it the DeepDisp provider (P6b); or :music | :deepdisp | a function f(ld)
    rtau_source::Symbol = :parent   # :parent = top-hat profile of the level-`parent_level` unigrid parent (P5);  :nested = the embedded field's own nested δ (P6b, needs target.centre)
    R_N_guess::Float64 = 0.1        # starting R_N (h⁻¹Mpc) of the nested r_τ pre-pass (the pre-pass iterates until the finest patch covers r_τ)
    n_amr::Int = 3                  # P6a: AMR levels the zoom runs with; topgrid spacing h_top = dx(levelmax − n_amr), so level n_amr resolves the fine particles
    fine_pad_cells::Float64 = 8.0   # fine-tier half-extent = R_N + fine_pad_cells·dx_fine
    amr_footprint::Bool = true      # size the fine tier to cover the refined blocks' reach (see `deep_zoom_layout`); false for pure-geometry tests
    zone_margin_cells::Float64 = 2.0  # extra coverage of zone S by cells ≤ h_top, in units of h_top (MUSIC alignment + patch-centre quantisation)
    # ADR-0008 P1d production rules, enforced by the layout/driver for hierarchies deeper than `deepdisp_above` (where `psi_provider = :auto` selects the DeepDisp provider)
    deepdisp_above::Int = 20          # hierarchies with levelmax > this use `ZoomLPT.DeepDisp.deepdisp_provider()` (MUSIC's own displacements are accurate to ~level 20-25)
    deep_pad::Int = 16                # margin pad (MUSIC `padding`, cells per level) for DeepDisp hierarchies
    used_frac::Float64 = 0.7          # the used radius stays within this fraction of each level's inscribed footprint sphere
    deep_root_min::Int = 7            # root level ≥ 7 (128³)
    ext_validity_check::Bool = true   # P9c: refuse layouts whose refined level-1 union (≥ 8√3 h_top) reaches beyond the validity radius of Φ_ext (R_S − t/2); false only for debugging
end

"Does a hierarchy with `lmax` levels fall under the P1d DeepDisp production rules of `spec`?"
is_deep(spec::DeepZoomSpec, lmax::Integer) = lmax > spec.deepdisp_above

"""
    deep_rules_check(spec, lmax; padding, G, l_top, Rcov, R_T, throw_on_fail=true) -> NamedTuple

The P1d production rules for a DeepDisp hierarchy (ADR-0008): root ≥ 128³ (`levelmin ≥ deep_root_min`), MUSIC margin `padding ≥ deep_pad`, and the used radius ≤ `used_frac` of each level's inscribed
footprint sphere `G[ℓ − levelmin + 1]` (half-extent about the target): at the finest outside level `l_top` the used radius is `Rcov = R_S + t/2 + margin`, and at the inside levels it is `R_T`
(checked on the coarsest inside level, i.e. the finest level whose patch reaches R_T).  Returns the ratios; throws with the numbers when a rule is violated.
"""
function deep_rules_check(spec::DeepZoomSpec, lmax::Integer; padding::Real, G::AbstractVector, l_top::Integer, Rcov::Real, R_T::Real, throw_on_fail::Bool=true)
    msgs = String[]
    spec.levelmin >= spec.deep_root_min || push!(msgs, "root level $(spec.levelmin) < $(spec.deep_root_min) (root must be ≥ $(2^spec.deep_root_min)³)")
    padding >= spec.deep_pad || push!(msgs, "MUSIC padding $padding < margin pad $(spec.deep_pad)")
    iG(l) = G[l-spec.levelmin+1]
    r_top = Rcov / iG(l_top)
    r_top <= spec.used_frac || push!(msgs, "finest outside level $l_top: used radius R_S + t/2 + margin = $(round(Rcov, sigdigits=4)) is $(round(r_top, digits=3)) of its inscribed sphere $(round(iG(l_top), sigdigits=4)) (> $(spec.used_frac))")
    l_in = lmax
    while l_in > spec.levelmin + 1 && iG(l_in) < R_T; l_in -= 1; end
    r_in = R_T / iG(l_in)
    r_in <= spec.used_frac || push!(msgs, "coarsest inside level $l_in: R_T = $(round(R_T, sigdigits=4)) is $(round(r_in, digits=3)) of its inscribed sphere $(round(iG(l_in), sigdigits=4)) (> $(spec.used_frac))")
    (isempty(msgs) || !throw_on_fail) || error("P1d production rules violated for the DeepDisp hierarchy: " * join(msgs, "; "))
    return (; ok=isempty(msgs), msgs, r_top, r_in, l_in)
end

"""
    tophat_profile(qrel, delta, V, radii) -> y

δ̄(<r) = Σ_{s<r} V δ / Σ_{s<r} V for each r in `radii` (cells by centre distance `s = |qrel|` from the target; `delta` at D = 1).  Multiply by D(z_end).
"""
function tophat_profile(qrel::AbstractMatrix, delta::AbstractVector, V::AbstractVector, radii::AbstractVector)
    s = vec(sqrt.(sum(abs2, qrel; dims=1)))
    o = sortperm(s); ss = s[o]; cv = cumsum(V[o]); cd = cumsum(V[o] .* delta[o])
    y = similar(float.(radii))
    for (i, r) in enumerate(radii)
        k = searchsortedlast(ss, r)
        y[i] = k == 0 ? NaN : cd[k] / cv[k]
    end
    return y
end

"""
    tophat_profile_binned(qrel, delta, V, radii) -> y

`tophat_profile` without the global sort (IC-fast 2): every element's V and V delta are binned at the first radius >= its distance (threaded), the profile is the
ratio of the cumulative sums.  Same quantity; the summation order differs (round-off, ~1e-16 relative).  `radii` must be increasing.
"""
function tophat_profile_binned(qrel::AbstractMatrix, delta::AbstractVector, V::AbstractVector, radii::AbstractVector)
    nr = length(radii); N = size(qrel, 2); r = Float64.(radii)
    nch = max(1, min(N, 4 * Threads.nthreads())); bv = [zeros(nr) for _ in 1:nch]; bd = [zeros(nr) for _ in 1:nch]
    Threads.@threads for ch in 1:nch
        lo = div((ch - 1) * N, nch) + 1; hi = div(ch * N, nch); a = bv[ch]; b = bd[ch]
        @inbounds for e in lo:hi
            se = sqrt(qrel[1, e]^2 + qrel[2, e]^2 + qrel[3, e]^2)
            k = searchsortedfirst(r, se)
            k <= nr || continue
            a[k] += V[e]; b[k] += V[e] * delta[e]
        end
    end
    cv = cumsum(sum(bv)); cd = cumsum(sum(bd))
    return [cv[i] > 0 ? cd[i] / cv[i] : NaN for i in 1:nr]
end

"First crossing of `y` from ≥ τ to < τ (log-linear interpolation in r), starting at `rstart`; NaN if none (T4 `env_t4.jl`)."
function crossing_radius(r::AbstractVector, y::AbstractVector, τ::Real; rstart::Real=first(r))
    i0 = findfirst(>=(rstart), r)
    i0 === nothing && return NaN
    for i in i0:length(r)-1
        if y[i] >= τ && y[i+1] < τ
            f = (y[i] - τ) / (y[i] - y[i+1]); return exp(log(r[i]) + f * (log(r[i+1]) - log(r[i])))
        end
    end
    return NaN
end

"""
    deep_zoom_levels(spec, R_N) -> (; R_T, w, levelmax, dx_fine, ref_extent)

`levelmax` from `fine_per_RN`; `ref_extent` = full side of the finest MUSIC patch as a box fraction: 2(R_N + 8 dx_fine)/L.  MUSIC does not put the patch exactly on `ref_center`
(observed +0.3..0.45 h⁻¹Mpc in one axis at levelmin 7); the driver reads the actual centre back with `music_level_center` and re-centres `ref_center` once.
"""
function deep_zoom_levels(spec::DeepZoomSpec, R_N::Real)
    L = spec.boxlength
    lmax = spec.levelmax !== nothing ? spec.levelmax : max(spec.levelmin + 2, ceil(Int, log2(L * spec.fine_per_RN / R_N)))
    dx0 = L / 2^spec.levelmin
    return (; R_T=spec.shell_factor * R_N, w=spec.w_factor * spec.shell_factor * R_N, levelmax=lmax, dx_fine=L / 2^lmax,
            ref_extent=2 * (R_N + 8 * L / 2^lmax) / L)
end

"""
    music_patch_extents(; E_f, lmax, levelmin, padding, L) -> Vector{Float64}

GUARANTEED half-extent (h⁻¹Mpc) about the finest patch's centre of every MUSIC level `levelmin:lmax` (index 1 = levelmin) for a fine region of half-extent `E_f`
(MUSIC2 `mesh.hh`, `refinement_hierarchy`: the finest patch contains the requested box, rounded outward to even cells; level ℓ−1 contains the child patch halved plus `padding`
cells of its own on every side, again rounded outward).  Recursion in cells: g_lmax = E_f/dx − 1 (the patch centre, which becomes `q_ref`, is within one cell of the requested
centre), g_{ℓ−1} = g_ℓ/2 + padding.  Used to size MUSIC's region so that zone S is covered by cells of spacing ≤ h_top (checked afterwards by `nested_setup`).
"""
function music_patch_extents(; E_f::Real, lmax::Int, levelmin::Int, padding::Real, L::Real)
    G = zeros(lmax - levelmin + 1)
    g = E_f / (L / 2.0^lmax) - 1
    G[end] = g * L / 2.0^lmax
    for l in lmax:-1:levelmin+1
        g = g / 2 + padding
        G[l-levelmin] = g * L / 2.0^(l - 1)
    end
    G[1] = Inf                      # levelmin covers the whole box
    return G
end


"""
    ext_validity_check(; h_top, R_S, t, n_amr, margin_cells = 2, what = "layout")

HARD rule (ADR-0008 P9c): the refined levels' Dirichlet rings carry Φ_ext, an interior multipole series valid only to R_valid = R_S − t/2.  With B = 16 blocks the refined level-1 union is at least one
block cube about the target, i.e. reaches ≥ 8√3 h_top (13.9 h_top) from the centre (the footprint cascade usually makes it larger).  A layout with `R_union > R_valid − margin_cells·h_top` is refused with the numbers.
"""
function ext_validity_check(; h_top::Real, R_S::Real, t::Real, n_amr::Integer, margin_cells::Real=2.0, what::AbstractString="layout")
    n_amr > 0 || return (; ok=true, R_union=0.0, R_valid=R_S - t / 2)
    R_union = 8 * sqrt(3.0) * h_top; R_valid = R_S - t / 2
    R_union <= R_valid - margin_cells * h_top ||
        error("$what: the refined union (>= 8√3 h_top = $(round(R_union, sigdigits=4)) h⁻¹Mpc about the target) reaches beyond the validity radius of Φ_ext, R_S − t/2 = $(round(R_valid, sigdigits=4)) " *
              "(margin $(margin_cells) h_top): refined-level forces would be wrong (ADR-0008 P9c).  Need R_S − t/2 − $(margin_cells) h_top ≥ 13.9 h_top, i.e. the outermost tier/topgrid cell h_top ≤ $(round((R_valid) / (8 * sqrt(3.0) + margin_cells), sigdigits=3)) " *
              "(R_T ≳ 9 outermost-tier blocks).  Use a finer topgrid (fewer AMR levels) or a larger R_T.")
    return (; ok=true, R_union, R_valid)
end

"""
    deep_zoom_layout(spec, R_N, w) -> NamedTuple

Consistent geometry of one deep zoom, ADR-0008 P6a (replaces the P5 rule "finest patch = R_N + 8 dx").  Given the region radius `R_N` and the zone-S width `w` (chosen FIRST from the
table-validity requirement), the topgrid, the MUSIC region and the AMR depth follow:
* `lmax` (from `fine_per_RN`, or `spec.levelmax`), `dx_fine = L/2^lmax`;
* topgrid spacing `h_top = dx(l_top)`, `l_top = lmax − n_amr`: AMR level n_amr has the cell size of the fine particles, so the fine particles are resolved by refined blocks;
* `R_T = shell_factor·R_N`, `R_S = R_T + w`, taper `t = 4 h_top`, covered radius `Rcov = R_S + t/2 + zone_margin_cells·h_top`;
* fine region half-extent `E_f = max(R_N + fine_pad_cells·dx_fine, E_amr)` (the fine tier; `E_amr` = the reach of the level-1 refined blocks, see the code), MUSIC `padding` = the smallest integer ≥ 8 such that the guaranteed half-extent of level `l_top`
  (`music_patch_extents`) is ≥ Rcov: zone S, its taper and the margin are then covered by cells with dx ≤ h_top and `nested_setup` never sees a coarser cell there.  Only the coarse
  levels grow with the padding (cheap); the finest patch stays at R_N;
* topgrid size `NB` (multiple of 16) so that the isolated box L_dom = NB·h_top is 2.4 Rcov.
"""
function deep_zoom_layout(spec::DeepZoomSpec, R_N::Real, w::Real)
    L = spec.boxlength
    lmax = spec.levelmax !== nothing ? spec.levelmax : max(spec.levelmin + spec.n_amr + 1, ceil(Int, log2(L * spec.fine_per_RN / R_N)))
    l_top = lmax - spec.n_amr
    l_top > spec.levelmin || error("deep_zoom_layout: n_amr = $(spec.n_amr) puts the topgrid level $l_top at or below levelmin = $(spec.levelmin) (levelmax = $lmax)")
    dx_f = L / 2.0^lmax; h_top = L / 2.0^l_top
    R_T = spec.shell_factor * R_N; R_S = R_T + w; t = 4h_top
    Rcov = R_S + t / 2 + spec.zone_margin_cells * h_top
    E_f = R_N + spec.fine_pad_cells * dx_f
    # AMR footprint (BlockAMR, B = 16): a level-1 block is 8 h_top wide and the nesting rim around the refinement-driving core (|q| < R_N/2) adds one whole block on each side,
    # so the refined level-1 region reaches max(R_N/2, tile) + tile + 2 h_top from the centre (+ 0.1 R_N of infall).  The fine tier must cover it, or heavy particles end up in refined blocks.
    tile1 = 8h_top
    E_amr = spec.amr_footprint && spec.n_amr > 0 ? max(0.5R_N, tile1) + tile1 + 2h_top + 0.1R_N : 0.0
    E_f = max(E_f, E_amr)
    # P1d: if the finest level itself reaches R_T (no coarse inside shell), its used radius R_T must stay within `used_frac` of its inscribed sphere: padding cannot help, so widen the fine patch
    is_deep(spec, lmax) && E_f > R_T && (E_f = max(E_f, R_T / spec.used_frac + dx_f))
    deep = is_deep(spec, lmax)
    deep && spec.levelmin < spec.deep_root_min && error("deep_zoom_layout: DeepDisp hierarchy (levelmax $lmax > $(spec.deepdisp_above)) needs a root level ≥ $(spec.deep_root_min) (128³, P1d), got levelmin = $(spec.levelmin)")
    pad = deep ? max(8, spec.deep_pad) : 8
    G = music_patch_extents(; E_f, lmax, levelmin=spec.levelmin, padding=pad, L)
    ok_(G) = deep ? deep_rules_check(spec, lmax; padding=pad, G, l_top, Rcov, R_T, throw_on_fail=false).ok : G[l_top-spec.levelmin+1] >= Rcov
    while !ok_(G)
        pad += 1
        pad > 4096 && error("deep_zoom_layout: cannot cover R_cov = $Rcov" * (deep ? " within $(spec.used_frac) of the inscribed spheres (P1d rules)" : ""))
        G = music_patch_extents(; E_f, lmax, levelmin=spec.levelmin, padding=pad, L)
        # MUSIC refuses a patch of more than half the box ("subgrid larger than half box") at level levelmin+1: the padding cannot grow beyond that
        2 * G[2] > L / 2 && error("deep_zoom_layout: covering R_cov = $(round(Rcov, sigdigits=4))" * (deep ? " within $(spec.used_frac) of the inscribed sphere of level $l_top (P1d)" : "") *
                                  " needs padding $pad, whose level-$(spec.levelmin + 1) patch (half-extent $(round(G[2], sigdigits=4))) exceeds half the box: use more AMR levels (coarser l_top), a smaller zone S, or a larger fine tier")
    end
    NB = max(64, 16 * cld(ceil(Int, 2.4 * Rcov / h_top), 16))          # P9c: 64 is the default minimum topgrid
    spec.ext_validity_check && ext_validity_check(; h_top, R_S, t, n_amr=spec.n_amr, what="deep_zoom_layout")
    nfine = (2E_f / dx_f)^3
    return (; lmax, l_top, n_amr=spec.n_amr, dx_fine=dx_f, h_top, R_N=Float64(R_N), R_T, R_S, w=Float64(w), t, Rcov, E_f, padding=pad, G,
            ref_extent=2E_f / L, NB, L_dom=NB * h_top, n_fine_cells=nfine)
end

"""
    nested_synthetic(; L = 100.0, levelmin = 7, lmax = 48, centre = (0.5, 0.5, 0.5), E_f, padding = 8, order = 2, bulk = zeros(3, order),
                       psi_local = nothing) -> (; src, origin, patches)

A synthetic MUSIC-like nested hierarchy `levelmin:lmax` (any depth, Int128 lattice bookkeeping) for tests: the finest patch contains the box of half-extent `E_f` (h⁻¹Mpc) about the
lattice point nearest `centre` (box fractions); level ℓ−1 contains the child patch halved plus `padding` cells, all rounded outward to even cells — MUSIC2's rule in `mesh.hh` —
and `levelmin` is the full box.  ψ is zero everywhere except for the uniform `bulk` (3×order; the target's own displacement, kept in `NestedSources.bulk`) unless
`psi_local(level, start, n, order) -> Vector{Array{Float64,4}}` supplies the stored local ψ of a patch.  `origin` is the exact `lattice_origin`-like NamedTuple of q_ref.
"""
function nested_synthetic(; L::Real=100.0, levelmin::Int=7, lmax::Int=48, centre=(0.5, 0.5, 0.5), E_f::Real, padding::Int=8, order::Int=2,
                          bulk=zeros(3, order), psi_local=nothing)
    dxf = L / 2.0^lmax
    c = ntuple(a -> Int128(round(BigFloat(centre[a]) * BigFloat(2)^lmax)), 3)
    ce = Int128(ceil(E_f / dxf))
    il = [c[a] - ce for a in 1:3]; ir = [c[a] + ce for a in 1:3]
    il .-= mod.(il, 2); ir .+= mod.(ir, 2)
    starts = Dict{Int,NTuple{3,Int128}}(); sizes = Dict{Int,NTuple{3,Int128}}()
    starts[lmax] = Tuple(il); sizes[lmax] = Tuple(ir .- il)
    for l in lmax-1:-1:levelmin+1
        il = [fld(il[a], 2) - padding for a in 1:3]; ir = [cld(ir[a], 2) + padding for a in 1:3]
        il .-= mod.(il, 2); ir .+= mod.(ir, 2)
        starts[l] = Tuple(il); sizes[l] = Tuple(ir .- il)
        all(il .>= 0) && all(ir .<= Int128(2)^l) || error("nested_synthetic: level $l patch leaves the box (centre too close to the edge or padding too large)")
    end
    starts[levelmin] = (0, 0, 0); sizes[levelmin] = ntuple(_ -> Int128(2)^levelmin, 3)
    pieces = Any[]
    for l in levelmin:lmax
        n = Int.(sizes[l]); st = starts[l]
        child = nothing
        if l < lmax
            cs = starts[l+1]; cn = sizes[l+1]
            lo = ntuple(a -> Int(cs[a] ÷ 2 - st[a]), 3); hi = ntuple(a -> lo[a] + Int(cn[a] ÷ 2), 3)
            child = (lo, hi)
        end
        psi = psi_local === nothing ? [zeros(n[1], n[2], n[3], 3) for _ in 1:order] : psi_local(l, st, n, order)
        push!(pieces, (; level=l, n=Tuple(n), start=Tuple(Int64.(st)), child, psi, delta=nothing))
    end
    idx2 = ntuple(a -> Int128(2) * (starts[lmax][a] + sizes[lmax][a] ÷ 2), 3)       # q_ref = patch centre
    origin = (; level=lmax, idx2, boxlength=Float64(L))
    q_ref = collect(lattice_origin_position(origin))
    src = _nested_assemble(L, levelmin, q_ref, pieces; bulk, origin)
    return (; src, origin, starts, sizes)
end

"""
    hybrid_particles(src::NestedSources, R_T; a0, Omega_m, order=src.order) -> NamedTuple

The multi-mass N-body particle set of the hybrid zoom from the INSIDE nested sources: every own cell with centre distance s < R_T from the target is one particle of
mass V = dx_ℓ³ (single / 2³ / 4³ ... = MUSIC levels ℓ_max, ℓ_max−1, ...), at x = q + Σ Dⁿψ_n, p = a³E D′ Σ n Dⁿ⁻¹ψ_n (D = D(a0) of `growth_D`).

P7a: with `law::LawTime` the orders of `src` are the growth components (+ 2LPT) and x = q + Σ_o W_o(D0) ψ_o, p = a³E(a0) Σ_o (dW_o/da) ψ_o with the THETA-BASED dW_o/da of the law
(radiation-aware E, no f·H·ψ); `Omega_m` is then unused.  `law = nothing` is the legacy path, unchanged.

FRAME-RELATIVE output (ADR-0008 P6a): the frame is x_c(a0) = q_ref + Σ D0ⁿ m_n (m_n = V-weighted mean ψ_n of the set).  `xrel` (3×n Float64) = x − x_c(a0) = qrel + Σ D0ⁿ(ψ_n − m_n)
and `prel` = p − p_f(a0) = a³E D′ Σ n D0ⁿ⁻¹(ψ_n − m_n), both formed from the STORED local ψ (the bulk ψ of the target never enters, no big-number cancellation): exact to 1e-16 of the
distance at any level.  Also returned: `x_c0_rel` = Σ D0ⁿ m_n (= x_c(a0) − q_ref, the frame offset the table's x_c is relative to), `x_c0` (absolute, Float64, bookkeeping only),
`p` (absolute canonical momentum, legacy: p = p_f + prel in Float64), `V`, `level`, `qrel`, `mean_psi` (absolute, 3×order), `q_ref`.
"""
function hybrid_particles(src::NestedSources, R_T::Real; a0::Real, Omega_m::Real, order::Int=src.order, law=nothing)
    law === nothing || return _hybrid_particles_law(src, R_T, a0, order, law)
    D0 = growth_D(a0; Ωm=Omega_m); Dp = growth_dDda(a0; Ωm=Omega_m)
    pref = a0^3 * pm_E(a0, Omega_m) * Dp
    ids = [e for e in 1:length(src) if sqrt(src.qrel[1, e]^2 + src.qrel[2, e]^2 + src.qrel[3, e]^2) < R_T]
    isempty(ids) && error("hybrid_particles: no cell inside R_T = $R_T")
    n = length(ids)
    mloc = _mean_psi_local(src, R_T)                           # the mean of the stored local ψ itself (no bulk added and removed)
    m = mloc .+ src.bulk                                       # absolute, 3×order (= nested_mean_psi)
    xrel = Matrix{Float64}(undef, 3, n); prel = zeros(3, n); qrel = src.qrel[:, ids]
    for (a, e) in enumerate(ids), c in 1:3
        v = src.qrel[c, e]; Dn = 1.0
        for o in 1:order
            dpsi = src.psi[o][c, e] - mloc[c, o]
            prel[c, a] += pref * o * Dn * dpsi
            Dn *= D0
            v += Dn * dpsi
        end
        xrel[c, a] = v
    end
    xc0_rel = zeros(3); Dn = 1.0; pf = zeros(3); Dm = 1.0
    for o in 1:order
        pf .+= pref * o * Dm .* m[:, o]; Dm *= D0
        Dn *= D0; xc0_rel .+= Dn .* m[:, o]
    end
    p = prel .+ pf
    lev = [src.levels[Int(src.li[e])] for e in ids]
    return (; xrel, prel, p, V=src.V[ids], level=lev, qrel, x_c0_rel=xc0_rel, x_c0=src.q_ref .+ xc0_rel, a_start=Float64(a0), D0, mean_psi=m, q_ref=copy(src.q_ref), R_T=Float64(R_T),
            p_f0=pf)
end

function _hybrid_particles_law(src::NestedSources, R_T::Real, a0::Real, order::Int, law)
    D0 = lt_D(law, a0); w = lt_weights(law, D0)[1:order]; dwda = lt_dWda(law, D0)[1:order]
    pref = a0^3 * lt_E(law, a0)
    # IC-fast 3: threaded selection and per-particle loop (bit-identical: per-element arithmetic, ids in index order)
    rT = Float64(R_T); qr = src.qrel
    ids = _tfindall(e -> sqrt(qr[1, e]^2 + qr[2, e]^2 + qr[3, e]^2) < rT, 1:length(src))
    isempty(ids) && error("hybrid_particles: no cell inside R_T = $R_T")
    n = length(ids)
    mloc = _mean_psi_local(src, R_T); m = mloc .+ src.bulk
    xrel = Matrix{Float64}(undef, 3, n); prel = zeros(3, n); qrel = Matrix{Float64}(undef, 3, n)
    Threads.@threads for a in 1:n
        e = ids[a]
        @inbounds for c in 1:3
            qrel[c, a] = src.qrel[c, e]
            v = src.qrel[c, e]
            for o in 1:order
                dpsi = src.psi[o][c, e] - mloc[c, o]
                prel[c, a] += pref * dwda[o] * dpsi
                v += w[o] * dpsi
            end
            xrel[c, a] = v
        end
    end
    xc0_rel = zeros(3); pf = zeros(3)
    for o in 1:order
        pf .+= pref * dwda[o] .* m[:, o]; xc0_rel .+= w[o] .* m[:, o]
    end
    lev = Vector{eltype(src.levels)}(undef, n); Threads.@threads for a in 1:n; @inbounds lev[a] = src.levels[Int(src.li[ids[a]])]; end
    return (; xrel, prel, p=prel .+ pf, V=src.V[ids], level=lev, qrel, x_c0_rel=xc0_rel, x_c0=src.q_ref .+ xc0_rel, a_start=Float64(a0), D0, mean_psi=m, q_ref=copy(src.q_ref), R_T=Float64(R_T), p_f0=pf)
end

"V-weighted mean of the STORED local ψ_n (no bulk added) over the elements with |qrel| < R: the mean_psi of `nested_mean_psi` minus `src.bulk`, without the cancellation."
function _mean_psi_local(s::NestedSources, R::Real)
    m = zeros(3, s.order); Vt = 0.0
    for e in 1:length(s)
        r2 = s.qrel[1, e]^2 + s.qrel[2, e]^2 + s.qrel[3, e]^2
        r2 < R^2 || continue
        Vt += s.V[e]
        for o in 1:s.order, c in 1:3
            m[c, o] += s.V[e] * s.psi[o][c, e]
        end
    end
    Vt > 0 || error("_mean_psi_local: no element within R = $R")
    return m ./ Vt
end

# ---------------------------------------------------------------------------------------------------------------------------------------------
# exact absolute origin: integer lattice index + fraction (kept for output bookkeeping; never enters the simulation)
# ---------------------------------------------------------------------------------------------------------------------------------------------
"""
    lattice_origin(m::MusicFields, l) -> (; level, idx2, boxlength)

The centre of the interior block of level `l` (= `q_ref` of `music_level_center`) as an EXACT integer: `idx2 = 2·start + n` (Int128, in half-cells of level `l`, TRUE box frame, mod 2^l
per axis), so that q_ref = idx2/2 · L/2^l.  Int128 is safe to level 120; Float64 positions are exact only to level ~35.
"""
function lattice_origin(m::MusicFields, l::Integer)
    lev = music_level(m, l); st = music_true_start(m, l)
    return (; level=Int(l), idx2=ntuple(a -> Int128(2) * Int128(st[a]) + Int128(lev.n[a]), 3), boxlength=m.boxlength)
end
"Float64 position (h⁻¹Mpc) of a `lattice_origin` (not unwrapped; ≈ 1e-16·L accurate)."
lattice_origin_position(o) = ntuple(a -> Float64(o.idx2[a]) / 2.0 * (o.boxlength / 2.0^o.level), 3)
"""
    lattice_absolute_position(o, rel) -> (; cell, frac)

Absolute position of the point at `rel` (3 Float64, h⁻¹Mpc, relative to the origin `o`) as an exact level-`o.level` cell index (Int128, floor) plus the fraction of a cell in [0,1)
(Float64): the fraction carries `rel/dx` to full Float64 precision, so the result is exact to 1e-16 cell at any depth.
"""
function lattice_absolute_position(o, rel)
    dx = o.boxlength / 2.0^o.level
    cell = Vector{Int128}(undef, 3); frac = zeros(3)
    for a in 1:3
        r = rel[a] / dx                                           # cells, Float64 (|r| ≲ 10³·… so exact enough)
        base = Int128(floor(r)); f = r - floor(r)
        h2 = o.idx2[a]                                           # half-cell numerator: centre = h2/2 cells
        c = h2 ÷ 2 + base; f += (h2 % 2) / 2
        if f >= 1.0; f -= 1.0; c += 1; end
        cell[a] = c; frac[a] = f
    end
    return (; cell=Tuple(cell), frac=Tuple(frac))
end

"""
Write the hybrid IC file (`format = deepzoom-ics/1`): positions `xrel` and momenta `prel` RELATIVE to the frame at a_start (x_c0 = q_ref + `x_c0_rel`; p_f0), plus the exact
lattice origin of q_ref (`origin = lattice_origin(...)`, stored as strings `q_ref_idx2`) and the legacy absolute `p`; readable by `read_deep_zoom_ics` (and, via its `x`, by the old
`HybridZoom(x = ...)` path).
"""
function write_deep_zoom_ics(path::AbstractString, ic; attrs=Dict{String,Any}(), origin=nothing, format::Int=1, boxlength=nothing)
    format == 2 && return _write_deep_zoom_ics2(path, ic; attrs, origin, boxlength).path      # deepzoom-ics/2 (deepzoom_ics2.jl): 31 B/particle
    format == 1 || error("write_deep_zoom_ics: format must be 1 or 2")
    HDF5.h5open(path, "w") do h
        a = HDF5.attributes(h)
        a["format"] = "deepzoom-ics/1"; a["a_start"] = ic.a_start; a["R_T"] = ic.R_T; a["q_ref"] = ic.q_ref; a["x_c0"] = ic.x_c0
        a["x_frame"] = "xrel, prel relative to the frame at a_start: x = x_c0 + xrel, x_c0 = q_ref + x_c0_rel; p = p_f0 + prel"
        if haskey(ic, :x_c0_rel)
            a["x_c0_rel"] = ic.x_c0_rel; a["p_f0"] = ic.p_f0
        end
        if origin !== nothing
            a["q_ref_level"] = origin.level; a["q_ref_idx2"] = join(string.(origin.idx2), ","); a["boxlength"] = origin.boxlength
        end
        for (k, v) in attrs; haskey(a, String(k)) || (a[String(k)] = v); end
        h["xrel"] = ic.xrel; h["p"] = ic.p; h["V"] = ic.V; h["level"] = Int64.(ic.level); h["qrel"] = ic.qrel; h["mean_psi"] = ic.mean_psi
        haskey(ic, :prel) && (h["prel"] = ic.prel)
    end
    return path
end

"""
    read_deep_zoom_ics(path; lean = false) -> NamedTuple

Reads deepzoom-ics/1 and /2 (the compact format of `deepzoom_ics2.jl`) with the same fields (+ `format`, `mean_psi`).  `lean = true` keeps the run-side
memory small: for /2 `xrel`, `x`, `q`, `p`, `V` are exact lazy views (no Float64 per-particle copies; `prel` Float32, `level` UInt8); for /1 `x` and `p` are `nothing`.

The MUSIC2-nested IC reader for `BlockAMR.HybridZoom`: fields `x` (3×n Float64 WORLD = x_c0 + xrel; legacy), `p`, `V`, `level`, `q` (= qrel), `RT`, `a_start`, `q_c` (= q_ref),
plus the FRAME-RELATIVE exact `xrel`, `prel` (`nothing` in files written before P6a), `x_c0_rel` (`nothing` in old files) and `origin` (`lattice_origin` NamedTuple, or `nothing`).
Use `HybridZoom(...; x_rel = ic.xrel, p_rel = ic.prel)` for deep zooms: the world `x` is a Float64 sum, exact only to ~1e-14 h⁻¹Mpc (level ≲ 35).
"""
function read_deep_zoom_ics(path::AbstractString; lean::Bool=false)
    HDF5.h5open(path, "r") do h
        a = HDF5.attributes(h)
        fmt = read(a["format"])
        fmt == "deepzoom-ics/2" && return _read_deep_zoom_ics2(h; lean)
        fmt == "deepzoom-ics/1" || error("read_deep_zoom_ics($path): not a deepzoom-ics/1 or /2 file")
        if lean          # v1, lean: the stored arrays only (no world x, no second p copy)
            xc0 = read(a["x_c0"])
            origin = haskey(a, "q_ref_idx2") ?
                     (; level=Int(read(a["q_ref_level"])), idx2=Tuple(parse.(Int128, split(read(a["q_ref_idx2"]), ','))), boxlength=Float64(read(a["boxlength"]))) : nothing
            return (; x=nothing, xrel=read(h["xrel"]), prel=haskey(h, "prel") ? read(h["prel"]) : nothing, x_c0=xc0, x_c0_rel=haskey(a, "x_c0_rel") ? read(a["x_c0_rel"]) : nothing,
                    p_f0=haskey(a, "p_f0") ? read(a["p_f0"]) : nothing, origin, p=nothing, V=read(h["V"]), level=Int.(read(h["level"])), q=read(h["qrel"]), RT=read(a["R_T"]),
                    RN=haskey(a, "R_N") ? read(a["R_N"]) : NaN, a_start=read(a["a_start"]), q_c=read(a["q_ref"]), target="deepzoom", format=fmt,
                    mean_psi=haskey(h, "mean_psi") ? read(h["mean_psi"]) : nothing)
        end
        xrel = read(h["xrel"]); xc0 = read(a["x_c0"])
        origin = haskey(a, "q_ref_idx2") ?
                 (; level=Int(read(a["q_ref_level"])), idx2=Tuple(parse.(Int128, split(read(a["q_ref_idx2"]), ','))), boxlength=Float64(read(a["boxlength"]))) : nothing
        (; x=xrel .+ xc0, xrel, prel=haskey(h, "prel") ? read(h["prel"]) : nothing, x_c0=xc0, x_c0_rel=haskey(a, "x_c0_rel") ? read(a["x_c0_rel"]) : nothing,
           p_f0=haskey(a, "p_f0") ? read(a["p_f0"]) : nothing, origin,
           p=read(h["p"]), V=read(h["V"]), level=Int.(read(h["level"])), q=read(h["qrel"]), RT=read(a["R_T"]),
           RN=haskey(a, "R_N") ? read(a["R_N"]) : NaN, a_start=read(a["a_start"]), q_c=read(a["q_ref"]), target="deepzoom", format=fmt,
           mean_psi=haskey(h, "mean_psi") ? read(h["mean_psi"]) : nothing)
    end
end


# ---------------------------------------------------------------------------------------------------------------------------------------------
# P7a: nested sources for a scale-dependent growth law (r components + optional 2LPT)
# ---------------------------------------------------------------------------------------------------------------------------------------------
export nested_sources_law
"""
    nested_sources_law(m1, m2; q_ref, D, law::GrowthLaw, make_provider, origin=nothing) -> NestedSources

One `NestedSources` whose orders are the r growth components ψ^(i) = nested solution of δ̂·B_i(k) (`make_provider(filter, order) -> provider`, e.g. `(f, o) -> ZoomLPT.DeepDisp.deepdisp_provider(; order = o, filter = f)`),
followed (if `m2 !== nothing`) by the 2LPT displacement of the UNFILTERED field (weight D_eff², scale-independent regime only; its provider is `make_provider(nothing, 2)`).
All pieces share one level layout.  Pair it with `LawTime(law, bg; order2 = m2 !== nothing)` in `nested_setup(...; law)` / `hybrid_particles(...; law)`.
"""
function nested_sources_law(m1, m2; q_ref, D, law, make_provider, origin=nothing)
    r = size(law.c, 1)
    comps = [nested_sources(m1, nothing; q_ref, D, provider=make_provider(lin_Bfun(law, i), 1), origin) for i in 1:r]
    s0 = comps[1]
    for s in comps; (length(s) == length(s0) && s.qrel == s0.qrel) || error("component sources differ in geometry"); end
    psi = Matrix{Float64}[s.psi[1] for s in comps]
    bulk = hcat([s.bulk[:, 1] for s in comps]...)
    if m2 !== nothing
        s2 = nested_sources(m1, m2; q_ref, D, provider=make_provider(nothing, 2), origin)
        length(s2) == length(s0) || error("2LPT source geometry differs")
        push!(psi, s2.psi[2]); bulk = hcat(bulk, s2.bulk[:, 2])
    end
    return NestedSources(s0.L, s0.levelmin, s0.q_ref, size(bulk, 2), s0.levels, s0.level_dx, s0.level_n, s0.level_start, s0.level_offsets, s0.level_sizes, s0.li, s0.qrel, s0.V,
                         psi, bulk, s0.delta)
end

# ---------------------------------------------------------------------------------------------------------------------------------------------
# P9: the many-nested-level hybrid.  Particle TIERS j = 0..J−1 (tier 0 = the fine region), spacing d_j = 2^j dx_f, mass 8^j m_f, each tier a MUSIC level
# (ℓ_j = lmax − j) restricted to its own spherical Lagrangian shell r_in_j ≤ s < r_out_j; the LPT table starts at R_T = r_out_{J−1}.
# ---------------------------------------------------------------------------------------------------------------------------------------------
export ext_validity_check, coarse_tile_check, tier_shell_check, many_level_layout, tier_radii, merged_lattice_tiling, tier_softening, tier_of_radius

"""
    tier_softening(d; soft_fac = 1/2.38, eps_min = 0.0) -> ε

SOFTENING RULE of the many-level hybrid: a tier-j particle stands for a cube of side d_j (its own block), so its force must be that of a cube, not a point:
the Plummer-equivalent softening of a uniform cube of side d is ε = d/2.38 (equal central potential).  Hence ε_j = max(eps_min, soft_fac·d_j) with `soft_fac = 1/2.38`
for every tier: ε_j/d_j is the same on all levels (the same discreteness noise per tier), ε_j ∝ 2^j.  `eps_min` = the finest AMR cell size, which floors the fine tier.
On a grid code the particle's effective softening is the grid cell h of the level where it is deposited/gathered: a tier with d_j/2.38 > h needs the cube-shaped
(sub-point) deposit/gather of `BlockAMR.set_tier_softening!`, a tier with d_j/2.38 ≤ h is already smoothed enough by the grid.
"""
tier_softening(d::Real; soft_fac::Real=1 / 2.38, eps_min::Real=0.0) = max(Float64(eps_min), soft_fac * Float64(d))

"Tier index (1-based, 1 = fine) of a Lagrangian radius `s` given the outer radii `r_out`; `s ≥ r_out[end]` returns `length(r_out)+1` (the table)."
tier_of_radius(s::Real, r_out::AbstractVector) = searchsortedfirst(r_out, s; lt=(a, b) -> a <= b)


"""
    tier_radii(; R_f, R_T, dx_f, mode = :geometric, n_tiers = nothing, growth = 2.0, N_tier = nothing) -> Vector (outer radius of each tier, last = R_T)

The radius rule of `many_level_layout` on its own (no MUSIC bookkeeping): see there.
"""
function tier_radii(; R_f::Real, R_T::Real, dx_f::Real, mode::Symbol=:geometric, n_tiers=nothing, growth::Real=2.0, N_tier=nothing)
    R_T > R_f > 0 || error("tier_radii: need R_T > R_f > 0")
    r_out = Float64[]
    if mode === :geometric
        g = Float64(growth); g > 1 || error("growth must be > 1")
        J = n_tiers === nothing ? ceil(Int, log(R_T / R_f) / log(g) - 1e-9) + 1 : Int(n_tiers)
        J >= 2 || error("need at least 2 tiers")
        gg = (R_T / R_f)^(1 / (J - 1))
        r_out = [R_f * gg^j for j in 0:J-1]; r_out[end] = R_T
    elseif mode === :equal_count
        N0 = 4π / 3 * R_f^3 / dx_f^3
        Nt = N_tier === nothing ? N0 : Float64(N_tier)
        push!(r_out, Float64(R_f)); j = 0
        while r_out[end] < R_T
            j += 1
            push!(r_out, min(R_T, cbrt(r_out[end]^3 + 3Nt * (dx_f * 2.0^j)^3 / (4π))))
            j > 60 && error("tier_radii: :equal_count did not reach R_T in 60 tiers")
        end
    else
        error("mode must be :geometric or :equal_count")
    end
    return r_out
end

"""
    coarse_tile_check(; R_f, h_top, B, R_S, t, nbuf = 1, margin_cells = 2, what = "layout") -> (; ok, R_union, R_valid)

HARD rule (ADR-0008 P10d): the static refined union is the fine sphere dilated by the coarsest tile and its buffer, R_union ≈ R_f + (1 + nbuf)·B·h_top (the level-0 block of B topgrid cells, one buffer tile; B = 8, h_top = 16 cells, R_f = 81:
337 cells predicted, 332 measured), and it must stay inside the Φ_ext validity sphere R_S − t/2 − margin·h_top.  Complements `ext_validity_check` (which assumes B = 16 blocks and no fine radius).  Errors with the numbers.
"""
function coarse_tile_check(; R_f::Real, h_top::Real, B::Int, R_S::Real, t::Real, nbuf::Int=1, margin_cells::Real=2.0, what::AbstractString="layout")
    R_union = R_f + (1 + nbuf) * B * h_top; R_valid = R_S - t / 2 - margin_cells * h_top
    R_union <= R_valid || error("$what: the refined union R_f + (1+nbuf) B h_top = $(round(R_union, sigdigits=4)) (B = $B blocks of h_top = $(round(h_top, sigdigits=4)), coarsest tile $(round(B * h_top, sigdigits=4))) exceeds the Φ_ext validity " *
                                "radius R_S − t/2 − $(margin_cells) h_top = $(round(R_valid, sigdigits=4)) (ADR-0008 P10d): use a smaller B or topgrid cell h_top, or a larger R_S.")
    return (; ok=true, R_union, R_valid)
end

"""
    tier_shell_check(; r_out, dx_f, B = 8, what = "layout") -> (; ok, min_width, required)

HARD rule (ADR-0008 P10c; the tier-following static refinement of BlockAMR with block size `B` and trim margin `marg_fac = 3`): every tier shell j ≥ 1, [r_out[j], r_out[j+1]), must be at least
(2B + 1) finest cells wide, so that the refined tiles (B cells of the finest level, plus the dilation tile) of the inner tiers never reach into a shell whose tier is coarser than the tile level.
Verified for B = 8, one buffer tile: shells of 17.9 and 21.8 fine cells keep the refinement-restriction violation at a_start to 0 % and 0.8 % of the tier (limit 2 %), whereas 18-22-cell shells
with the old 1× trim margin and B = 8 gave 43-47 % and with B = 16 more than 77 %.  For other B the rule is a conservative extrapolation.  Errors with the numbers.
"""
function tier_shell_check(; r_out::AbstractVector, dx_f::Real, B::Int=8, what::AbstractString="layout")
    req = (2B + 1) * dx_f
    ws = [r_out[j+1] - r_out[j] for j in 1:length(r_out)-1]
    isempty(ws) && return (; ok=true, min_width=Inf, required=req)
    bad = findall(<(req - 1e-12 * req), ws)
    isempty(bad) || error("$what: tier shell(s) $(bad) are $(round.(ws[bad] ./ dx_f, digits=1)) finest cells wide, but the tier-refinement rule needs ≥ (2B+1) = $(2B + 1) cells (B = $B): " *
                          "refined tiles of the inner tiers would reach into coarser tiers (ADR-0008 P10c).  Widen the shells (larger R_T/R_f or fewer tiers) or reduce B.")
    return (; ok=true, min_width=minimum(ws), required=req)
end

"""
    many_level_layout(; R_f, R_T, dx_f, L, n_tiers = nothing, growth = 2.0, mode = :geometric, N_tier = nothing, levelmin = 7, deep_pad = 16, used_frac = 0.7,
                        R_L = nothing, soft_fac = 1/2.38, eps_min = 0.0, margin_cells = 2) -> NamedTuple

Tier layout of the many-level hybrid (ADR-0008 P9): `R_f` the fine radius, `R_T` the LPT-valid radius (= the table's R_N, tier boundary to the table), `dx_f` the requested fine
spacing (snapped DOWN to `L/2^lmax`), `L` the box (h⁻¹Mpc).  Spacing doubles per tier (mass ×8).  Outer radii:
* `mode = :geometric` (default): r_j = R_f·g^j, j = 0..J−1 with g = `growth` (2 = doubling) and J = `n_tiers`, or, when `n_tiers === nothing`, J = ⌈log_g(R_T/R_f)⌉ + 1;
  g is then re-solved so that r_{J−1} = R_T exactly, g = (R_T/R_f)^{1/(J−1)} ≤ `growth` (so the last tier is not a sliver);
* `mode = :equal_count`: the tier-j shell holds `N_tier` particles (default: the fine tier's count), r_j³ = r_{j−1}³ + 3 N_tier d_j³/4π, until R_T is reached (the last tier is clipped).
Returns `tiers` (index j = 0.., `level` = MUSIC level, `d`, `mass_ratio`, `r_in`, `r_out`, `n_part` = shell volume/d³ (the CONTINUUM count: exact tiling adds the
skin, see `merged_lattice_tiling`), `eps` softening, `n_cells_music` = (2G_ℓ/d)³ cells MUSIC generates on that level), the totals, and the MUSIC settings: `padding` = the smallest
pad ≥ `deep_pad` such that every tier's used radius r_out is ≤ `used_frac` of the guaranteed half-extent of its level (P1d rules, `music_patch_extents`), `E_f` the fine patch half-extent,
`ref_extent` (box fraction), `levelmax`, `lowest_tier_level` (must stay above `levelmin`).
"""
function many_level_layout(; R_f::Real, R_T::Real, dx_f::Real, L::Real, n_tiers::Union{Nothing,Integer}=nothing, growth::Real=2.0, mode::Symbol=:geometric,
                           N_tier::Union{Nothing,Real}=nothing, levelmin::Int=7, deep_pad::Int=16, used_frac::Real=0.7, R_L=nothing,
                           soft_fac::Real=1 / 2.38, eps_min::Real=0.0, margin_cells::Real=2.0, w_factor::Real=0.64, check_ext::Bool=true, check_tiles::Bool=true, tile_B::Int=8, tile_nbuf::Int=1, check_union::Bool=true)
    lmax = ceil(Int, log2(L / dx_f) - 1e-9); dxf = L / 2.0^lmax
    r_out = tier_radii(; R_f, R_T, dx_f=dxf, mode, n_tiers, growth, N_tier); J = length(r_out)
    # P9c: tier-following refinement puts h_top = the outermost tier's block; Φ_ext must be valid over the refined union
    h_top = dxf * 2.0^(J - 1); R_S = R_T * (1 + w_factor)
    extchk = check_ext ? ext_validity_check(; h_top, R_S, t=4h_top, n_amr=J - 1, margin_cells, what="many_level_layout") : (; ok=false, R_union=NaN, R_valid=NaN)
    check_ext && check_union && coarse_tile_check(; R_f, h_top, B=tile_B, R_S, t=4h_top, nbuf=tile_nbuf, margin_cells, what="many_level_layout")
    NB = max(64, 16 * cld(ceil(Int, 2.4 * (R_S + 4h_top) / h_top), 16))
    check_tiles && tier_shell_check(; r_out, dx_f=dxf, B=tile_B, what="many_level_layout")
    r_in = vcat(0.0, r_out[1:end-1])
    # MUSIC nesting: the finest patch half-extent E_f must hold the fine sphere inside `used_frac` of its inscribed sphere; every coarser tier j sits on level lmax − j
    E_f = R_f / used_frac + dxf
    lowest = lmax - (J - 1)
    lowest > levelmin || error("many_level_layout: the coarsest tier would sit on level $lowest ≤ levelmin = $levelmin (use fewer tiers or a finer root)")
    pad = deep_pad; G = music_patch_extents(; E_f, lmax, levelmin, padding=pad, L)
    # relative tolerance: for the finest tier G[end] = R_f/used_frac analytically, so r_out[1] <= used_frac*G[end] is an EQUALITY that float rounding can break (P15 R_f = 59.0786 kpc/h, P16 fix)
    okG(G) = all(j -> r_out[j+1] <= used_frac * G[lmax-j-levelmin+1] * (1 + 1e-9), 0:J-1)
    while !okG(G)
        pad += 1; pad > 4096 && error("many_level_layout: cannot cover the tiers within the P1d rules")
        G = music_patch_extents(; E_f, lmax, levelmin, padding=pad, L)
        2 * G[2] > L / 2 && error("many_level_layout: padding $pad makes the level-$(levelmin + 1) patch exceed half the box")
    end
    tiers = map(0:J-1) do j
        d = dxf * 2.0^j; l = lmax - j; Gl = G[l-levelmin+1]
        (; j, level=l, d, mass_ratio=8^j, r_in=r_in[j+1], r_out=r_out[j+1],
         n_part=4π / 3 * (r_out[j+1]^3 - r_in[j+1]^3) / d^3, eps=tier_softening(d; soft_fac, eps_min=(j == 0 ? eps_min : 0.0)),
         n_cells_music=(2Gl / d)^3, G=Gl, used=r_out[j+1] / Gl)
    end
    n_tot = sum(t -> t.n_part, tiers); n_all = 4π / 3 * R_T^3 / dxf^3
    return (; tiers, J, lmax, dx_f=dxf, R_f=Float64(R_f), R_T=Float64(R_T), R_L=R_L, n_total=n_tot, n_allfine=n_all, saving=n_all / n_tot,
            padding=pad, E_f, ref_extent=2E_f / L, G, lowest_tier_level=lowest, growth=(R_T / R_f)^(1 / (J - 1)), mode,
            n_cells_music_total=sum(t -> t.n_cells_music, tiers), mass_ratio_total=8^(J - 1), h_top, NB, L_dom=NB * h_top, R_S, R_union_min=extchk.R_union, R_valid=extchk.R_valid)
end

"""
    merged_lattice_tiling(N, h, sfun, cfun, sizes, r_in, R_f, R_T) -> Vector{NTuple{4,Int}} of (size, I0, J0, K0)

EXACT tiling of the lattice points with s < R_T of an N³ periodic lattice by aligned cubic blocks of the side lengths `sizes` (ascending powers of two, `sizes[1] = 1`) — the merged-lattice
tiers of the P9 validation (parent ICs merged 2³, 4³, 8³ …).  `sfun(i, j, k)` = Lagrangian radius (physical, spacing `h`) of the lattice point (0-based, wrapped), `cfun(x, y, z)` that of a point given in lattice units (block centres, same radius units).
A block of side b = `sizes[m]` (m ≥ 2) is ONE particle iff (a) ALL its points have R_f ≤ s < R_T (fine particles are never merged, nothing crosses into the table) and (b) its centre has s ≥ `r_in[m-1]`
(the inner boundary of that tier); otherwise it is split into the blocks of the next smaller size `sizes[m-1]`, down to single points (accepted iff s < R_T).  A cell straddling a tier boundary therefore
goes to the finer tier, the interfaces are the 2:1-like refinement of an octree, the particle set tiles {s < R_T} exactly (table zone S starts at s ≥ R_T: no gap, no overlap), and the skin is hierarchical
(a layer of 8-blocks, then 4-blocks, … then singles) instead of singles only, which is what keeps the skin cost bounded for many tiers (see the P9 report).
"""
function merged_lattice_tiling(N::Int, h::Real, sfun, cfun, sizes::AbstractVector{<:Integer}, r_in::AbstractVector, R_f::Real, R_T::Real)
    sizes[1] == 1 || error("sizes[1] must be 1")
    length(r_in) == length(sizes) - 1 || error("r_in needs one entry per merged size")
    all(b -> b > 0 && ispow2(b), sizes) && issorted(sizes) || error("sizes must be ascending powers of two")
    bmax = sizes[end]; N % bmax == 0 || error("N must be divisible by the largest block")
    blocks = NTuple{4,Int}[]
    function rec!(m, I0, J0, K0)
        b = sizes[m]
        cc = cfun(I0 + b / 2, J0 + b / 2, K0 + b / 2)
        cc > R_T + b * h * 0.8660254 + 1e-9 && return                  # entire block beyond R_T (|point − centre| ≤ (√3/2) b h): nothing to do
        if m == 1
            sfun(I0, J0, K0) < R_T && push!(blocks, (1, I0, J0, K0))
            return
        end
        ok = cc >= r_in[m-1]
        if ok
            @inbounds for k in 0:b-1, j in 0:b-1, i in 0:b-1
                s = sfun(I0 + i, J0 + j, K0 + k)
                (s >= R_f && s < R_T) || (ok = false; break)
            end
        end
        if ok
            push!(blocks, (b, I0, J0, K0))
        else
            bc = sizes[m-1]
            for k in 0:b÷bc-1, j in 0:b÷bc-1, i in 0:b÷bc-1
                rec!(m - 1, I0 + i * bc, J0 + j * bc, K0 + k * bc)
            end
        end
    end
    M = length(sizes)
    for K in 0:bmax:N-1, J in 0:bmax:N-1, I in 0:bmax:N-1
        rec!(M, I, J, K)
    end
    return blocks
end

"""
    music_conv_fields(dir; backend, T = Float64, wait = true, shift = (0, 0, 0)) -> (; fields::Vector{MusicFields}, times)

T = Float64 by default: the device convolution then reproduces MUSIC to 1e-11 (Float32: 1-2e-6 rms, the FFT round-off).

IC-fast 2: the density hierarchies of a MUSIC noise dump (`[setup] noise_only = yes`, `noise_dump = dir`; DeepDisp.music_conv on `backend`, then MUSIC's
coarsening / patch cut / normalisation on the host), one MusicFields per transfer function (tf1 = the run's transfer_file, tf2 = density_tf2_file), in the
layout `read_music_generic` returns (Poisson grids, `:delta` only).
"""
function music_conv_fields(dir; backend, T=Float64, wait::Bool=true, shift=(0, 0, 0), noise=nothing, noise_spec=nothing, tabs=nothing, store=nothing, lmax_conv=nothing, dc_fix::Bool=true)
    t0 = time()
    r = DeepDisp.music_conv(dir; backend, T, wait, noise, noise_spec, tabs, alloc = store, lmax_conv, dc_fix)
    t1 = time(); out = MusicFields[]; meta = r.meta
    for t in 1:r.ntf
        g = DeepDisp.music_conv_finish(meta, r.data[t]; alloc = store, lmax_data = lmax_conv)          # (consumes r.data[t]; levels are deleted as they are converted)
        levs = MusicLevel[]
        for l in meta.levelmin:meta.levelmax
            p = meta.lev[l]; n = p.p_n; o = p.p_off
            st = l == meta.levelmin ? (0, 0, 0) : ntuple(a -> 2 * (levs[end].start[a] + o[a]), 3)
            if lmax_conv !== nothing && l > lmax_conv          # R7: levels above the dense base carry no fields (geometry only)
                push!(levs, MusicLevel(l, o, st, n, Dict{Symbol,Array{Float64,3}}())); continue
            end
            push!(levs, MusicLevel(l, l == meta.levelmin ? (0, 0, 0) : o, st, n, Dict{Symbol,Array{Float64,3}}(:delta => (store === nothing ? _crop_permute(g[l], n, 0) : _crop_permute(g[l], n, 0; out = store(:fld, t, l, n))))))
            store === nothing || DeepDisp.release!(store, g[l])
            delete!(g, l)
        end
        push!(out, MusicFields(meta.levelmin, meta.levelmax, meta.boxlength, 4, Tuple(shift), levs))
    end
    return (; fields=out, times=merge(r.times, Dict("finish" => time() - t1, "total" => time() - t0)))
end
