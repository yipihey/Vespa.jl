# T2a metrics C1-C6 exactly as frozen in ADR-0007 ("T2a setup and pass criteria (FROZEN ...)"), shared by the
# parent-side chaos-floor analysis (WP-G) and the zoom analysis.
#
#   A "run state" at one output redshift is described by
#       X     3 x n  positions of the run's particles whose lattice IDs are `ids_all` (any periodic wrapping)
#   The reference ("parent") and the tested run ("zoom" or the perturbed parent) are compared ID by ID.
#
# Conventions (all choices that the frozen text leaves open are listed here and in the report):
#   * h = h_mesh = L/256 = 1.953125 h^-1 Mpc.  All distances in h^-1 Mpc, thresholds in units of h.
#   * Target particle set `ids` = the z = 0 FoF members that lie in the zoom's zone N (Lagrangian s < R_N); for
#     random Lagrangian points: all lattice sites with s < R_L.  (The zoom only evolves zone N.)
#   * C1 centre: shrinking sphere (shrink 0.95 in radius per iteration, stop when the sphere holds fewer than
#     max(10, 10 % of the particles); centre = mean of the particles inside the last accepted sphere).
#   * C2: FoF (b = 0.2 of the mean spacing h) on the run's zone-N particles; the target group is the one that
#     contains most of `ids`; mass = its particle count; |dM/M| relative to the same quantity in the reference.
#   * C3: spherical-shell density of the run's zone-N particles about the REFERENCE centre, 12 log-spaced radial
#     bins in [r_min = h, r_max = R_200 - 2h] (bins "at least 2 cells inside R_200"); rms over bins of
#     ln(rho_run / rho_ref); returns NaN if r_max <= r_min (no bin exists).  R_200 is supplied by the caller
#     (T2a: R_200m of the parent z=0 halo; at h = 1.95 h^-1Mpc every target has R_200m - 2h < h, i.e. C3 is EMPTY;
#     `C3d` = same rms over [h, 8h] is reported as a clearly-labelled diagnostic).
#   * C4: median over ids of |x_run - x_ref| (periodic minimum image), in h.
#   * C5: |COM_N(run) - COM_N(ref)| in h, COM of the zone-N particles unwrapped about a reference point.
#   * C6: CIC density (cell size h, units of the mean density) on the mesh nodes within an Eulerian sphere of
#     radius R_N/2 about the REFERENCE centre; max |CDF_run - CDF_ref| of the two node-density samples (KS).
using Statistics

@inline minimg(d, L) = d - L * round(d / L)

"Wrap-aware vector minimum image: d = x - c componentwise."
function minimg_vec(X::AbstractMatrix, c::AbstractVector, L::Real)
    D = similar(X, Float64)
    @inbounds for j in axes(X, 2), k in 1:3
        D[k, j] = minimg(X[k, j] - c[k], L)
    end
    return D
end

"""
    shrinking_sphere(X, L; shrink=0.95, frac_stop=0.1, nmin=10) -> centre (3-vector, wrapped to [0,L))
"""
function shrinking_sphere(X::AbstractMatrix, L::Real; shrink = 0.95, frac_stop = 0.1, nmin = 10)
    n = size(X, 2)
    c = Float64.(X[:, 1])
    for _ in 1:3
        c = c .+ vec(mean(minimg_vec(X, c, L); dims = 2))
    end
    D = minimg_vec(X, c, L)
    r2 = vec(sum(abs2, D; dims = 1))
    R = sqrt(maximum(r2)); nstop = max(nmin, ceil(Int, frac_stop * n))
    cc = copy(c)
    while true
        Rn = R * shrink
        sel = findall(<(Rn^2), sum(abs2, minimg_vec(X, cc, L); dims = 1) |> vec)
        length(sel) < nstop && break
        cc = cc .+ vec(mean(minimg_vec(X[:, sel], cc, L); dims = 2))
        R = Rn
    end
    return mod.(cc, L)
end

"Mean of the points X about the reference point `ref` (periodic): ref + <minimg(X - ref)>, NOT wrapped."
com_unwrapped(X::AbstractMatrix, ref::AbstractVector, L::Real) = ref .+ vec(mean(minimg_vec(X, ref, L); dims = 2))

# ---- FoF on a small point set (cell lists + union-find), periodic box L, linking length ell ----
function fof_points(X::AbstractMatrix, L::Real, ell::Real)
    n = size(X, 2); nc = max(1, floor(Int, L / ell)); cs = L / nc
    cell(v) = mod(floor(Int, mod(v, L) / cs), nc)
    cells = Dict{Tuple{Int,Int,Int},Vector{Int}}()
    for j in 1:n
        push!(get!(cells, (cell(X[1, j]), cell(X[2, j]), cell(X[3, j])), Int[]), j)
    end
    parent = collect(1:n)
    function find(i)
        while parent[i] != i
            parent[i] = parent[parent[i]]; i = parent[i]
        end
        return i
    end
    ell2 = ell^2
    for ((cx, cy, cz), lst) in cells
        for ox in -1:1, oy in -1:1, oz in -1:1
            key = (mod(cx + ox, nc), mod(cy + oy, nc), mod(cz + oz, nc))
            haskey(cells, key) || continue
            for i in lst, j in cells[key]
                j > i || continue
                d2 = 0.0
                for k in 1:3
                    d = minimg(X[k, i] - X[k, j], L); d2 += d * d
                end
                if d2 < ell2
                    ri, rj = find(i), find(j)
                    ri != rj && (parent[max(ri, rj)] = min(ri, rj))
                end
            end
        end
    end
    return [find(i) for i in 1:n]
end

"C2 ingredient: FoF mass (particle count) of the group of `X` (zone-N particles) holding most of the particles flagged in `member` (Bool vector)."
function target_fof_count(X::AbstractMatrix, member::AbstractVector{Bool}, L::Real, ell::Real)
    root = fof_points(X, L, ell)
    cnt = Dict{Int,Int}(); tot = Dict{Int,Int}()
    for j in eachindex(root)
        tot[root[j]] = get(tot, root[j], 0) + 1
        member[j] && (cnt[root[j]] = get(cnt, root[j], 0) + 1)
    end
    isempty(cnt) && return 0
    best = argmax(cnt)
    return tot[best]
end

"C3: rms over `nbin` log radial bins in [rmin, rmax) of ln(rho_run/rho_ref); X* = zone-N particle positions (equal masses). Frozen C3: rmax = R_200 - 2h."
function profile_rms(Xrun::AbstractMatrix, Xref::AbstractMatrix, cref::AbstractVector, L::Real, h::Real, rmax::Real; rmin = h, nbin = 12)
    (isfinite(rmax) && rmax > rmin) || return NaN
    edges = exp.(range(log(rmin), log(rmax); length = nbin + 1))
    function counts(X)
        D = minimg_vec(X, cref, L); r = vec(sqrt.(sum(abs2, D; dims = 1)))
        c = zeros(nbin)
        for ri in r
            (ri >= rmin && ri < rmax) || continue
            b = searchsortedlast(edges, ri); c[min(b, nbin)] += 1
        end
        return c
    end
    cr, cf = counts(Xrun), counts(Xref)
    ok = (cr .> 0) .& (cf .> 0)
    return any(ok) ? sqrt(mean(log.(cr[ok] ./ cf[ok]) .^ 2)) : NaN
end

"CIC node densities (units of the mean: n V/h^3 per particle, V/h^3 = 1) at mesh nodes within radius R of `c` (periodic, node positions (i-1)h)."
function cic_sphere_nodes(X::AbstractMatrix, c::AbstractVector, R::Real, L::Real, h::Real)
    nloc = ceil(Int, R / h) + 3          # local mesh half-width in nodes
    i0 = round.(Int, c ./ h)             # nearest node index (0-based) to the centre
    M = 2nloc + 1
    rho = zeros(M, M, M)
    for j in axes(X, 2)
        # position relative to the local-mesh origin node (i0 - nloc)*h, minimum image
        u = ntuple(k -> minimg(X[k, j] - (i0[k] - nloc) * h, L) / h, 3)
        all(k -> 0 <= u[k] < M - 1, 1:3) || continue
        f = ntuple(k -> floor(Int, u[k]), 3); w = ntuple(k -> u[k] - f[k], 3)
        for dz in 0:1, dy in 0:1, dx in 0:1
            rho[f[1]+dx+1, f[2]+dy+1, f[3]+dz+1] += (dx == 0 ? 1 - w[1] : w[1]) * (dy == 0 ? 1 - w[2] : w[2]) * (dz == 0 ? 1 - w[3] : w[3])
        end
    end
    vals = Float64[]
    for k in 1:M, j in 1:M, i in 1:M
        # node distance to c
        d = ntuple(l -> minimg((i0[l] - nloc + ((i, j, k)[l] - 1)) * h - c[l], L), 3)
        sqrt(d[1]^2 + d[2]^2 + d[3]^2) < R && push!(vals, rho[i, j, k])
    end
    return vals
end
"Max |CDF_a - CDF_b| of two samples (two-sample KS statistic)."
function ks_stat(a::AbstractVector, b::AbstractVector)
    sa, sb = sort(a), sort(b); allv = sort(vcat(sa, sb))
    m = 0.0
    for v in allv
        m = max(m, abs(searchsortedlast(sa, v) / length(sa) - searchsortedlast(sb, v) / length(sb)))
    end
    return m
end

"""
    target_metrics(; run, ref, ids_mask, L, h, R_N, R200, ...) -> NamedTuple(C1..C6, centres)

`run`, `ref`: NamedTuples `(XN = 3 x nN positions of ALL zone-N particles in lattice-index order, X6 = 3 x m
positions of the particles used for the C6 density sample (zone N for a zoom; for the reference pass the full
parent field near the target if wanted))`.  `ids_mask::Vector{Bool}` (length nN) flags the target particles
among the zone-N particles.  Returns the six frozen quantities in the units of the table (h_mesh, fractions).
"""
function target_metrics(; run, ref, ids_mask::AbstractVector{Bool}, L::Real, h::Real, R_N::Real, R200::Real)
    Xr, Xf = run.XN, ref.XN
    cr = shrinking_sphere(Xr[:, ids_mask], L); cf = shrinking_sphere(Xf[:, ids_mask], L)
    C1 = sqrt(sum(abs2, minimg.(cr .- cf, L))) / h
    Mr = target_fof_count(Xr, ids_mask, L, 0.2h); Mf = target_fof_count(Xf, ids_mask, L, 0.2h)
    C2 = Mf > 0 ? abs(Mr - Mf) / Mf : NaN
    C3 = profile_rms(Xr, Xf, cf, L, h, R200 - 2h)          # frozen definition (NaN if R_200 - 2h <= h: no bin)
    C3d = profile_rms(Xr, Xf, cf, L, h, 8h)                 # DIAGNOSTIC (not frozen): bins in [h, 8h]
    d4 = [sqrt(sum(k -> minimg(Xr[k, j] - Xf[k, j], L)^2, 1:3)) for j in findall(ids_mask)]
    C4 = median(d4) / h
    com_r = com_unwrapped(Xr, cf, L); com_f = com_unwrapped(Xf, cf, L)
    C5 = sqrt(sum(abs2, com_r .- com_f)) / h
    vr = cic_sphere_nodes(run.X6, cf, R_N / 2, L, h); vf = cic_sphere_nodes(ref.X6, cf, R_N / 2, L, h)
    C6 = ks_stat(vr, vf)
    return (; C1, C2, C3, C3d, C4, C5, C6, centre_run = cr, centre_ref = cf, M_run = Mr, M_ref = Mf)
end

"Lagrangian distance s of every lattice site (cell-centred, N^3, lattice index e = i + N(j-1) + N^2(k-1)) to `qc` (periodic minimum image)."
function lagr_radii(qc::AbstractVector, L::Real, N::Int)
    h = L / N; s = Vector{Float64}(undef, N^3)
    Threads.@threads for k in 1:N
        dz = minimg((k - 0.5) * h - qc[3], L)
        for j in 1:N
            dy = minimg((j - 0.5) * h - qc[2], L)
            for i in 1:N
                dx = minimg((i - 0.5) * h - qc[1], L)
                s[i+N*(j-1)+N^2*(k-1)] = sqrt(dx * dx + dy * dy + dz * dz)
            end
        end
    end
    return s
end
