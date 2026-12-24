# gravity_bsmg.jl — ADR-0009 S5: block-sparse masked multigrid for the level Poisson solve.
#
# The dense solver (`solve_gravity_level_mg!`, gravity.jl) gathers every connected cluster of a level into its own
# bounding-box pyramid and cycles each cluster separately: per-cluster launch multiplication (M1 L6: 53 clusters × 60
# cycles × ~90 launches), dense-box memory (9.5 GB of pyramids at 1.9× in the out-of-core W-cycle) and a host cluster
# build per regrid (~1 s on N1).  This file solves the SAME equation on the SAME union with the SAME Dirichlet ring, with
# a hierarchy built from the blocks themselves:
#
#   MG level 0   the level's block pool (B³ interiors).  Stencils read across block faces through a face-neighbour table
#                (6 list positions per block, 0 = no sibling); where there is no sibling the pool's own ghost cell is
#                the Dirichlet value (prolonged from the parent by the pre-pass, unchanged).  No ghost exchange inside
#                the solve.
#   MG level 1   one C³ block (C = B/2) per pool block — the 2:1 coarsening of a B-aligned block is exactly one block.
#   MG level k   C³ blocks agglomerated 2:1 (block key ÷ 2) from level k−1, with child / parent / face-neighbour tables.
#                The hierarchy stops at the first level where no block has a neighbour: every connected component is
#                then one C³ block, solved by a fixed number of symmetric Gauss–Seidel sweeps in one workgroup.
#
# Coarse operators are GALERKIN for piecewise-constant aggregation, A_{k+1} = Pᵀ A_k P: a variable-coefficient 7-point
# stencil (diagonal D, face weights w) computed on the device from the child tables.  D counts every fine face that
# leaves the aggregate's masked children — including the faces to unmasked (Dirichlet) cells — so the coarse problem
# knows exactly where the irregular union's boundary is.  The dense solver's rediscretised coarse grids with the
# expansive "any child" mask place a Dirichlet-0 wall one coarse cell away from the true boundary, which over-corrects
# on small irregular clusters (the non-contraction that 236f542b's monotone guard had to catch, and the 60-cycle cap on
# M1's L6).  Restriction is Pᵀ (sum of the children); the coarse correction is scaled by ω (Galerkin-PC aggregation
# under-corrects smooth modes by 2× in the interior; ω ≈ 1.3–2, see `_bsmg_params`).
#
# The solve is in DEFECT-CORRECTION form: r0 = rhs − Lφ once (with the Dirichlet ring), then L e = r0 with homogeneous
# Dirichlet BCs on compact (ghost-free, nb·B³) vectors, then φ += e.  A f32 φ carries a residual floor ~ε·|φ|; the
# dense solver iterates on φ itself and stalls at that floor on the deep levels (|φ| ≫ h²ρ), which is the other half of
# the 60-cycle cap.  The correction e is small, so its residual reaches the tolerance.  The V-cycle (symmetric:
# red-black pre-sweeps, black-red post-sweeps, palindromic coarsest sweeps) preconditions conjugate gradients
# (`BAM_BSMG_KRYLOV=1`, default) or runs as a stationary iteration (`=0`).  ALL clusters of the level are one system:
# one launch per smoother / residual / transfer step for the whole level, whatever the number of clusters.
#
# Convergence (mgeps > 0): ‖r0 − L e‖∞ ≤ mgeps·‖rhs‖∞ over the level (plus the BAM_MGEPS2 / BAM_MGEPSREL legs), read
# one iteration late (pinned async copy + event; the next iteration is already queued — an extra CG iteration only
# improves e, so nothing is restored).  The monotone guard stays: the correction is applied (on the device, no host
# read) only if it is finite, bounded (max|e| < 1e8) and did not raise the defect.
#
# Smoothing (`_bsmg_params`): ν = 2 red-black pairs per side; on GPU backends with B = 8 the half sweeps of one smoothing
# phase run in ONE launch per level (communication-avoiding, BAM_BSMG_CA=1 default: block + face halo in shared memory,
# halo frozen for the phase) — ADR-0009 S5 measured −40 % launches and −27 % MG time for +25 % iterations.
# Memory: per level the integer tables and the coarse coefficients (≈ 0.75 of one compact fine vector); the fine work
# vectors (5–6 × nb·B³ f32) are ONE set shared by all levels (`_bs_scratch`), sized by the largest level.
#
# Selection: `set_mgsolver!(:sparse | :dense)` or ENV `BAM_MGSOLVER`.  Non-B-aligned block origins (possible with
# hand-placed `add_block!` offsets, never produced by the regrid) fall back to the dense solver.

const _MGSOLVER = Ref(:sparse)
const _BSMG_BE = Ref{Any}(nothing)               # backend of the current solve (CA kernels are GPU-only)
"Select the masked level-MG solver: `:sparse` (block-sparse, ADR-0009 S5, default) or `:dense` (per-cluster pyramids)."
function set_mgsolver!(s::Symbol)
    s in (:sparse, :dense) || error("set_mgsolver!: :sparse | :dense")
    _MGSOLVER[] = s
end
mgsolver() = _MGSOLVER[]
function _mgsolver_from_env!()
    m = get(ENV, "BAM_MGSOLVER", "")
    m == "" || set_mgsolver!(Symbol(m))
    return nothing
end

# per-solve statistics (bench / tests): solves, iterations, entry exits, guard reverts
const _BSMG_STATS = Dict{Symbol,Int}(:solves => 0, :iters => 0, :entry => 0, :revert => 0, :capped => 0)
# M21 S3b D7: per-level record of the block-sparse MG solves: level => [solves, solves that hit the cycle cap above the tolerance, last relative residual (defect/||rhs||inf), last cycle count, worst relative residual]
const MGREC = Dict{Int,Vector{Float64}}()
function _mgrec!(l::Int, rel::Float64, cyc::Int, capped::Bool)
    r = get!(() -> zeros(5), MGREC, l)
    r[1] += 1; capped && (r[2] += 1); r[3] = rel; r[4] = cyc; r[5] = max(r[5], rel)
    return nothing
end
reset_bsmg_stats!() = (for k in keys(_BSMG_STATS); _BSMG_STATS[k] = 0; end)
bsmg_stats() = copy(_BSMG_STATS)
# optional per-iteration defect history of the last solves (tests / convergence reports): push (l, iter, r∞) when on
const _BSMG_HIST = Ref{Any}(nothing)

# ── host tables ─────────────────────────────────────────────────────────────────────────────────────────────────────
# Face order: 1 −x, 2 +x, 3 −y, 4 +y, 5 −z, 6 +z.
# `per[d]` > 0: the blocks occupy every coordinate 0:per[d]-1 of a periodic axis, so its two ends are face neighbours; 0: no wrap.
function _face_table(keys::Vector{NTuple{3,Int64}}, per::NTuple{3,Int64} = (0, 0, 0))
    d = Dict{NTuple{3,Int64},Int32}()
    for (i, k) in enumerate(keys); d[k] = Int32(i); end
    n = length(keys)
    nbr = zeros(Int32, 6n)
    w(k) = ntuple(a -> per[a] > 0 ? mod(k[a], per[a]) : k[a], 3)
    for (i, k) in enumerate(keys)
        nbr[6(i-1)+1] = get(d, w((k[1]-1, k[2], k[3])), Int32(0)); nbr[6(i-1)+2] = get(d, w((k[1]+1, k[2], k[3])), Int32(0))
        nbr[6(i-1)+3] = get(d, w((k[1], k[2]-1, k[3])), Int32(0)); nbr[6(i-1)+4] = get(d, w((k[1], k[2]+1, k[3])), Int32(0))
        nbr[6(i-1)+5] = get(d, w((k[1], k[2], k[3]-1)), Int32(0)); nbr[6(i-1)+6] = get(d, w((k[1], k[2], k[3]+1)), Int32(0))
    end
    return nbr
end

"""
    _bsmg_host(lev, periodic = true) -> NamedTuple or nothing

HOST part of the block-sparse MG hierarchy (pure function of the level topology; built by an asynchronous-regrid
worker or on first use): face-neighbour table of the pool blocks, and per coarse level the block count, face
neighbours, children (8 per block, octant dx+2dy+4dz, 0 = absent) and parent + octant of every finer block.
`nothing` when the block origins are not B-aligned (dense fallback).  `periodic = false` (isolated root, `hier.phi_periodic`): the two ends
of an axis are never neighbours.
"""
function _bsmg_host(lev, periodic::Bool = true)
    B = lev.B; nb = length(lev.live)
    (nb == 0 || B % 4 != 0) && return nothing
    P = Int128(lev.P[1]); anc = lev.meta[lev.live[1]].origin
    keys = Vector{NTuple{3,Int64}}(undef, nb)
    # block coordinates relative to the anchor block, in [0, P/B); then UNWRAPPED per axis at the largest cyclic gap of the
    # occupied coordinates (ADR-0009 S7 fix: the S5 anchor-centred wrap cut every union wider than half the period —
    # faces between blocks on either side of anchor ± P/2 were lost from the face table and read stale ghosts)
    nbk = Int64(P ÷ B)
    for (n_, s) in enumerate(lev.live)
        o = lev.meta[s].origin
        r = ntuple(d -> mod(Int128(o[d]) - Int128(anc[d]), P), 3)
        all(x -> mod(x, B) == 0, r) || return nothing
        keys[n_] = ntuple(d -> Int64(r[d] ÷ B), 3)
    end
    st0 = ntuple(3) do d
        u = sort!(unique(k[d] for k in keys))
        best = u[1] + nbk - u[end]; start = u[1]            # the gap across the seam
        for i in 1:length(u)-1
            g = u[i + 1] - u[i]
            g > best && (best = g; start = u[i + 1])
        end
        start
    end
    keys = [ntuple(d -> mod(k[d] - st0[d], nbk), 3) for k in keys]
    # shift the keys to ≥ 0: fld-agglomeration then merges every pair of blocks within log2(extent) levels (blocks on
    # either side of a negative/positive 2^k boundary would otherwise never share a parent)
    kmin = ntuple(d -> minimum(k[d] for k in keys), 3)
    keys = [ntuple(d -> k[d] - kmin[d], 3) for k in keys]
    # an axis without any gap (the union spans the whole period, e.g. a slab) has no place to unwrap at: its ends are neighbours
    per = ntuple(d -> periodic && length(unique(k[d] for k in keys)) == nbk ? nbk : Int64(0), 3)
    nbr0 = _face_table(keys, per)
    # level 1 = the pool blocks (bijective), levels ≥ 2 agglomerated until no block has a neighbour
    lv = Vector{Any}()
    push!(lv, (n = nb, nbr = nbr0, child = Int32[], up = Int32[]))       # level 1 (child/up of level 1 are implicit)
    cur = keys; curnbr = nbr0
    while any(!=(0), curnbr) && length(lv) < 24
        d = Dict{NTuple{3,Int64},Int32}(); nk = NTuple{3,Int64}[]
        up = Vector{Int32}(undef, 2 * length(cur))                       # (parent index, octant) of each level-k block
        for (i, k) in enumerate(cur)
            ck = ntuple(a -> fld(k[a], 2), 3)
            j = get(d, ck, Int32(0))
            if j == 0
                push!(nk, ck); j = Int32(length(nk)); d[ck] = j
            end
            oc = (k[1] - 2ck[1]) + 2 * (k[2] - 2ck[2]) + 4 * (k[3] - 2ck[3])
            up[2i-1] = j; up[2i] = Int32(oc)
        end
        child = zeros(Int32, 8 * length(nk))
        for i in eachindex(cur)
            child[8 * (up[2i-1] - 1) + up[2i] + 1] = Int32(i)
        end
        per = ntuple(d -> iseven(per[d]) ? per[d] ÷ 2 : Int64(0), 3)     # an odd period does not agglomerate: the coarser levels drop the coupling across the seam (preconditioner only)
        nbr = _face_table(nk, per)
        push!(lv, (n = length(nk), nbr = nbr, child = child, up = up))
        cur = nk; curnbr = nbr
    end
    return (; nb, B, C = B ÷ 2, nbr0, levels = lv)
end

# ── kernels ─────────────────────────────────────────────────────────────────────────────────────────────────────────
# linear index of the neighbour of cell (i,j,k) of block b (size S) across face `f` in a compact S³-per-block vector,
# 0 when there is no neighbour block
@inline function _bs_nb(nbr, b::Int32, i::Int32, j::Int32, k::Int32, S::Int32, f::Int32)
    ii = i; jj = j; kk = k; bb = b
    if f == Int32(1)
        ii -= Int32(1); ii < Int32(0) && (bb = nbr[Int32(6)*(b-Int32(1))+Int32(1)]; ii = S - Int32(1))
    elseif f == Int32(2)
        ii += Int32(1); ii >= S && (bb = nbr[Int32(6)*(b-Int32(1))+Int32(2)]; ii = Int32(0))
    elseif f == Int32(3)
        jj -= Int32(1); jj < Int32(0) && (bb = nbr[Int32(6)*(b-Int32(1))+Int32(3)]; jj = S - Int32(1))
    elseif f == Int32(4)
        jj += Int32(1); jj >= S && (bb = nbr[Int32(6)*(b-Int32(1))+Int32(4)]; jj = Int32(0))
    elseif f == Int32(5)
        kk -= Int32(1); kk < Int32(0) && (bb = nbr[Int32(6)*(b-Int32(1))+Int32(5)]; kk = S - Int32(1))
    else
        kk += Int32(1); kk >= S && (bb = nbr[Int32(6)*(b-Int32(1))+Int32(6)]; kk = Int32(0))
    end
    bb == Int32(0) && return Int32(0)
    return (bb - Int32(1)) * S * S * S + (kk * S + jj) * S + ii + Int32(1)
end
@inline _bs_get(v, g::Int32) = g == Int32(0) ? 0.0f0 : @inbounds(v[g])
# Σ of the 6 neighbour values (homogeneous: absent = 0)
@inline function _bs_sum6(v, nbr, b, i, j, k, S)
    s = 0.0f0
    for f in Int32(1):Int32(6)
        s += _bs_get(v, _bs_nb(nbr, b, i, j, k, S, f))
    end
    return s
end
# Σ_f w_f v_f for the Galerkin coarse stencil: +faces use the cell's own w, −faces the −neighbour's w
@inline function _bs_wsum(v, wx, wy, wz, nbr, g::Int32, b, i, j, k, S)
    @inbounds begin
        gm = _bs_nb(nbr, b, i, j, k, S, Int32(1)); gp = _bs_nb(nbr, b, i, j, k, S, Int32(2))
        s = (gm == Int32(0) ? 0.0f0 : wx[gm] * v[gm]) + (gp == Int32(0) ? 0.0f0 : wx[g] * v[gp])
        gm = _bs_nb(nbr, b, i, j, k, S, Int32(3)); gp = _bs_nb(nbr, b, i, j, k, S, Int32(4))
        s += (gm == Int32(0) ? 0.0f0 : wy[gm] * v[gm]) + (gp == Int32(0) ? 0.0f0 : wy[g] * v[gp])
        gm = _bs_nb(nbr, b, i, j, k, S, Int32(5)); gp = _bs_nb(nbr, b, i, j, k, S, Int32(6))
        s += (gm == Int32(0) ? 0.0f0 : wz[gm] * v[gm]) + (gp == Int32(0) ? 0.0f0 : wz[g] * v[gp])
    end
    return s
end
@inline function _bs_cell(t, S::Int32)
    t0 = Int32(t) - Int32(1); S3 = S * S * S
    b = t0 ÷ S3 + Int32(1); c = t0 % S3
    return b, c % S, (c ÷ S) % S, c ÷ (S * S)
end

# r0 = rhs − Lφ on the pool (sibling values read across block faces, own ghost = Dirichlet where no sibling)
@kernel function _bs_defect_k!(r, @Const(phi), @Const(rhs), @Const(live_d), @Const(nbr), B::Int32, ng::Int32, nd::Int32,
                               stride::Int32)
    t = @index(Global)
    b, i, j, k = _bs_cell(t, B)
    @inbounds begin
        slot = live_d[b]
        base = (slot - Int32(1)) * stride
        idx = base + _lidx(i + ng, j + ng, k + ng, nd)
        s = 0.0f0
        for f in Int32(1):Int32(6)
            g = _bs_nb(nbr, b, i, j, k, B, f)
            if g == Int32(0)                    # no sibling: the own ghost holds the Dirichlet ring value
                o = f == Int32(1) ? -Int32(1) : f == Int32(2) ? Int32(1) : f == Int32(3) ? -nd :
                    f == Int32(4) ? nd : f == Int32(5) ? -nd * nd : nd * nd
                s += phi[idx + o]
            else
                g0 = g - Int32(1); bb = g0 ÷ (B * B * B) + Int32(1); cc = g0 % (B * B * B)
                s += phi[(live_d[bb] - Int32(1)) * stride + _lidx(cc % B + ng, (cc ÷ B) % B + ng, cc ÷ (B * B) + ng, nd)]
            end
        end
        r[t] = rhs[idx] - (s - 6.0f0 * phi[idx])
    end
end

# φ_pool += e (gated by the device guard flag S[iflag] ≠ 0 — no host read)
@kernel function _bs_apply_k!(phi, @Const(e), @Const(live_d), @Const(S), iflag::Int32, B::Int32, ng::Int32, nd::Int32,
                              stride::Int32)
    t = @index(Global)
    b, i, j, k = _bs_cell(t, B)
    @inbounds if S[iflag] != 0.0f0
        idx = (live_d[b] - Int32(1)) * stride + _lidx(i + ng, j + ng, k + ng, nd)
        phi[idx] += e[t]
    end
end

# level-0 (unit 7-point, homogeneous) red-black half sweep on compact e; zero = first sweep from e = 0
@kernel function _bs_relax0_k!(e, @Const(r), @Const(nbr), parity::Int32, B::Int32, zero::Bool)
    t = @index(Global)
    b, i, j, k = _bs_cell(t, B)
    @inbounds if ((i + j + k) & Int32(1)) == parity
        e[t] = zero ? -r[t] * (1.0f0 / 6.0f0) : (_bs_sum6(e, nbr, b, i, j, k, B) - r[t]) * (1.0f0 / 6.0f0)
    elseif zero
        e[t] = 0.0f0
    end
end

# q = L p (level 0, homogeneous)
@kernel function _bs_lap0_k!(q, @Const(p), @Const(nbr), B::Int32)
    t = @index(Global)
    b, i, j, k = _bs_cell(t, B)
    @inbounds q[t] = _bs_sum6(p, nbr, b, i, j, k, B) - 6.0f0 * p[t]
end

# level-1 rhs = Pᵀ (r − L e): the sum of the 8 children's residuals (one level-1 block per pool block)
@kernel function _bs_restrict01_k!(r1, @Const(e), @Const(r), @Const(nbr), B::Int32, C::Int32)
    t = @index(Global)
    b, I, J, K = _bs_cell(t, C)
    acc = 0.0f0
    @inbounds for dk in Int32(0):Int32(1), dj in Int32(0):Int32(1), di in Int32(0):Int32(1)
        i = Int32(2) * I + di; j = Int32(2) * J + dj; k = Int32(2) * K + dk
        g = (b - Int32(1)) * B * B * B + (k * B + j) * B + i + Int32(1)
        acc += r[g] - (_bs_sum6(e, nbr, b, i, j, k, B) - 6.0f0 * e[g])
    end
    @inbounds r1[t] = acc
end

# e0 += ω e1 (piecewise-constant prolongation, level 1 → 0)
@kernel function _bs_prolong10_k!(e, @Const(e1), ω::Float32, B::Int32, C::Int32)
    t = @index(Global)
    b, i, j, k = _bs_cell(t, B)
    @inbounds e[t] += ω * e1[(b - Int32(1)) * C * C * C + ((k ÷ Int32(2)) * C + j ÷ Int32(2)) * C + i ÷ Int32(2) + Int32(1)]
end

# coarse (Galerkin, variable-coefficient) red-black half sweep; unmasked cells (D = 0) stay 0
@kernel function _bs_relaxc_k!(e, @Const(r), @Const(D), @Const(wx), @Const(wy), @Const(wz), @Const(nbr), parity::Int32,
                               C::Int32, zero::Bool)
    t = @index(Global)
    b, i, j, k = _bs_cell(t, C)
    @inbounds begin
        d = D[t]
        if ((i + j + k) & Int32(1)) == parity && d > 0.0f0
            e[t] = zero ? -r[t] / d : (_bs_wsum(e, wx, wy, wz, nbr, Int32(t), b, i, j, k, C) - r[t]) / d
        elseif zero
            e[t] = 0.0f0
        end
    end
end

# level k+1 rhs = Pᵀ (r − A e) on level k (children through the child table)
@kernel function _bs_restrictc_k!(rc, @Const(e), @Const(r), @Const(D), @Const(wx), @Const(wy), @Const(wz), @Const(nbr),
                                  @Const(child), C::Int32)
    t = @index(Global)
    B_, I, J, K = _bs_cell(t, C)
    h = C ÷ Int32(2)
    oc = (I ÷ h) + Int32(2) * (J ÷ h) + Int32(4) * (K ÷ h)
    acc = 0.0f0
    @inbounds begin
        ch = child[Int32(8) * (B_ - Int32(1)) + oc + Int32(1)]
        if ch != Int32(0)
            for dk in Int32(0):Int32(1), dj in Int32(0):Int32(1), di in Int32(0):Int32(1)
                i = Int32(2) * (I % h) + di; j = Int32(2) * (J % h) + dj; k = Int32(2) * (K % h) + dk
                g = (ch - Int32(1)) * C * C * C + (k * C + j) * C + i + Int32(1)
                d = D[g]
                d > 0.0f0 && (acc += r[g] - (_bs_wsum(e, wx, wy, wz, nbr, g, ch, i, j, k, C) - d * e[g]))
            end
        end
        rc[t] = acc
    end
end

# e_k += ω e_{k+1}[parent cell] at masked level-k cells
@kernel function _bs_prolongc_k!(e, @Const(ec), @Const(D), @Const(up), ω::Float32, C::Int32)
    t = @index(Global)
    b, i, j, k = _bs_cell(t, C)
    @inbounds if D[t] > 0.0f0
        p = up[Int32(2) * b - Int32(1)]; oc = up[Int32(2) * b]
        h = C ÷ Int32(2)
        I = (oc & Int32(1)) * h + i ÷ Int32(2); J = ((oc >> Int32(1)) & Int32(1)) * h + j ÷ Int32(2)
        K = ((oc >> Int32(2)) & Int32(1)) * h + k ÷ Int32(2)
        e[t] += ω * ec[(p - Int32(1)) * C * C * C + (K * C + J) * C + I + Int32(1)]
    end
end

# Galerkin coefficients of level 1 from the unit pool stencil: D = 8·6 − 2·12 = 24, w = 4 toward a present neighbour
@kernel function _bs_gal1_k!(D, wx, wy, wz, @Const(nbr), C::Int32)
    t = @index(Global)
    b, i, j, k = _bs_cell(t, C)
    @inbounds begin
        D[t] = 24.0f0
        wx[t] = (i < C - Int32(1) || nbr[Int32(6)*(b-Int32(1))+Int32(2)] != Int32(0)) ? 4.0f0 : 0.0f0
        wy[t] = (j < C - Int32(1) || nbr[Int32(6)*(b-Int32(1))+Int32(4)] != Int32(0)) ? 4.0f0 : 0.0f0
        wz[t] = (k < C - Int32(1) || nbr[Int32(6)*(b-Int32(1))+Int32(6)] != Int32(0)) ? 4.0f0 : 0.0f0
    end
end

# Galerkin Pᵀ A_k P for level k+1: D_C = Σ_children D_c − 2·(internal face weights), w_{C,+a} = Σ_{children on +a} w_{c,+a}
@kernel function _bs_galc_k!(Dc, wxc, wyc, wzc, @Const(D), @Const(wx), @Const(wy), @Const(wz), @Const(child), C::Int32)
    t = @index(Global)
    B_, I, J, K = _bs_cell(t, C)
    h = C ÷ Int32(2)
    oc = (I ÷ h) + Int32(2) * (J ÷ h) + Int32(4) * (K ÷ h)
    dd = 0.0f0; ax = 0.0f0; ay = 0.0f0; az = 0.0f0
    @inbounds begin
        ch = child[Int32(8) * (B_ - Int32(1)) + oc + Int32(1)]
        if ch != Int32(0)
            for dk in Int32(0):Int32(1), dj in Int32(0):Int32(1), di in Int32(0):Int32(1)
                i = Int32(2) * (I % h) + di; j = Int32(2) * (J % h) + dj; k = Int32(2) * (K % h) + dk
                g = (ch - Int32(1)) * C * C * C + (k * C + j) * C + i + Int32(1)
                dd += D[g]
                if di == Int32(0); dd -= 2.0f0 * wx[g]; else; ax += wx[g]; end
                if dj == Int32(0); dd -= 2.0f0 * wy[g]; else; ay += wy[g]; end
                if dk == Int32(0); dd -= 2.0f0 * wz[g]; else; az += wz[g]; end
            end
        end
        Dc[t] = dd; wxc[t] = ax; wyc[t] = ay; wzc[t] = az
    end
end

# coarsest level: every block is an isolated component — one workgroup per C³ block runs the palindromic sweeps
# (R B R … R, nhalf half sweeps) from e = 0 with a barrier between colours (GPU backends)
@kernel function _bs_coarsest_k!(e, @Const(r), @Const(D), @Const(wx), @Const(wy), @Const(wz), C::Int32, nhalf::Int32)
    t = @index(Global)
    b, i, j, k = _bs_cell(t, C)
    @inbounds begin
        d = D[t]; rt = r[t]
        e[t] = (((i + j + k) & Int32(1)) == Int32(0) && d > 0.0f0) ? -rt / d : 0.0f0
        @synchronize
        base = (b - Int32(1)) * C * C * C
        for s in Int32(2):nhalf
            par = (s - Int32(1)) & Int32(1)
            if ((i + j + k) & Int32(1)) == par && d > 0.0f0
                g = Int32(t)
                acc = 0.0f0
                i > Int32(0)         && (acc += wx[g - Int32(1)] * e[g - Int32(1)])
                i < C - Int32(1)     && (acc += wx[g] * e[g + Int32(1)])
                j > Int32(0)         && (acc += wy[g - C] * e[g - C])
                j < C - Int32(1)     && (acc += wy[g] * e[g + C])
                k > Int32(0)         && (acc += wz[g - C * C] * e[g - C * C])
                k < C - Int32(1)     && (acc += wz[g] * e[g + C * C])
                e[g] = (acc - rt) / d
            end
            @synchronize
        end
    end
end

# ── communication-avoiding smoothing (BAM_BSMG_CA=1, GPU backends, B = 8): all the half sweeps of one smoothing phase in
# ONE launch.  One workgroup per block keeps the block and its 6 face halos in shared memory; the halos are read once at
# launch (from the input buffer — the output is a different buffer, so no workgroup reads another's partial update) and
# stay frozen for the k sweeps: block-local Gauss–Seidel inside, block Jacobi across faces.  A block plus its 1-cell face
# halo is all a k-sweep pass needs — the seam S3's pinned chunk streaming uses (chunk + ghosts suffices for k sweeps).
@inline _bs_hv(ei, nbr, b, i, j, k, S, f, zero) = zero ? 0.0f0 : _bs_get(ei, _bs_nb(nbr, b, i, j, k, S, f))
@kernel function _bs_relax0_ca_k!(eo, @Const(ei), @Const(r), @Const(nbr), nhalf::Int32, par0::Int32, zero::Bool)
    t = @index(Global)
    B = Int32(8); S = Int32(10)
    b, i, j, k = _bs_cell(t, B)
    sh = @localmem Float32 (1000,)
    p = ((k + Int32(1)) * S + (j + Int32(1))) * S + i + Int32(2)
    @inbounds begin
        rt = r[t]
        sh[p] = zero ? 0.0f0 : ei[t]
        i == Int32(0)         && (sh[p - Int32(1)] = _bs_hv(ei, nbr, b, i, j, k, B, Int32(1), zero))
        i == B - Int32(1)     && (sh[p + Int32(1)] = _bs_hv(ei, nbr, b, i, j, k, B, Int32(2), zero))
        j == Int32(0)         && (sh[p - S] = _bs_hv(ei, nbr, b, i, j, k, B, Int32(3), zero))
        j == B - Int32(1)     && (sh[p + S] = _bs_hv(ei, nbr, b, i, j, k, B, Int32(4), zero))
        k == Int32(0)         && (sh[p - S * S] = _bs_hv(ei, nbr, b, i, j, k, B, Int32(5), zero))
        k == B - Int32(1)     && (sh[p + S * S] = _bs_hv(ei, nbr, b, i, j, k, B, Int32(6), zero))
        @synchronize
        for s in Int32(0):nhalf-Int32(1)
            if ((i + j + k) & Int32(1)) == ((par0 + s) & Int32(1))
                sh[p] = (sh[p - Int32(1)] + sh[p + Int32(1)] + sh[p - S] + sh[p + S] + sh[p - S * S] + sh[p + S * S] - rt) *
                        (1.0f0 / 6.0f0)
            end
            @synchronize
        end
        eo[t] = sh[p]
    end
end
@kernel function _bs_relaxc_ca_k!(eo, @Const(ei), @Const(r), @Const(D), @Const(wx), @Const(wy), @Const(wz), @Const(nbr),
                                  nhalf::Int32, par0::Int32, zero::Bool)
    t = @index(Global)
    C = Int32(4); S = Int32(6)
    b, i, j, k = _bs_cell(t, C)
    sh = @localmem Float32 (216,)
    p = ((k + Int32(1)) * S + (j + Int32(1))) * S + i + Int32(2)
    @inbounds begin
        g = Int32(t)
        rt = r[t]; d = D[t]
        gxm = _bs_nb(nbr, b, i, j, k, C, Int32(1)); gym = _bs_nb(nbr, b, i, j, k, C, Int32(3)); gzm = _bs_nb(nbr, b, i, j, k, C, Int32(5))
        wxm = gxm == Int32(0) ? 0.0f0 : wx[gxm]; wym = gym == Int32(0) ? 0.0f0 : wy[gym]; wzm = gzm == Int32(0) ? 0.0f0 : wz[gzm]
        wxp = wx[g]; wyp = wy[g]; wzp = wz[g]
        sh[p] = zero ? 0.0f0 : ei[t]
        i == Int32(0)         && (sh[p - Int32(1)] = _bs_hv(ei, nbr, b, i, j, k, C, Int32(1), zero))
        i == C - Int32(1)     && (sh[p + Int32(1)] = _bs_hv(ei, nbr, b, i, j, k, C, Int32(2), zero))
        j == Int32(0)         && (sh[p - S] = _bs_hv(ei, nbr, b, i, j, k, C, Int32(3), zero))
        j == C - Int32(1)     && (sh[p + S] = _bs_hv(ei, nbr, b, i, j, k, C, Int32(4), zero))
        k == Int32(0)         && (sh[p - S * S] = _bs_hv(ei, nbr, b, i, j, k, C, Int32(5), zero))
        k == C - Int32(1)     && (sh[p + S * S] = _bs_hv(ei, nbr, b, i, j, k, C, Int32(6), zero))
        @synchronize
        for s in Int32(0):nhalf-Int32(1)
            if ((i + j + k) & Int32(1)) == ((par0 + s) & Int32(1)) && d > 0.0f0
                sh[p] = (wxm * sh[p - Int32(1)] + wxp * sh[p + Int32(1)] + wym * sh[p - S] + wyp * sh[p + S] +
                         wzm * sh[p - S * S] + wzp * sh[p + S * S] - rt) / d
            end
            @synchronize
        end
        eo[t] = sh[p]
    end
end

# CG scalar algebra on the device: S = [rz, pAp, rz_new, r∞, …]
@kernel function _bs_cg_x_k!(x, r, @Const(p), @Const(q), @Const(S))
    t = @index(Global)
    @inbounds begin
        pq = S[2]
        α = (isfinite(pq) && pq != 0.0f0) ? S[1] / pq : 0.0f0
        x[t] += α * p[t]
        r[t] -= α * q[t]
    end
end
@kernel function _bs_cg_p_k!(p, @Const(z), @Const(S))
    t = @index(Global)
    @inbounds begin
        rz = S[1]
        β = (isfinite(rz) && rz != 0.0f0) ? S[3] / rz : 0.0f0
        p[t] = z[t] + β * p[t]
    end
end
@kernel function _bs_scal_k!(S, i::Int32, j::Int32)       # S[i] = S[j]
    @inbounds S[i] = S[j]
end
# the monotone guard on the device: S[iflag] = 1 iff the correction is finite + bounded and the explicit defect
# r1 = ‖r0 − L e‖∞ (S[ir1]) did not grow beyond r0 (E[ir0]) unless it is at/below the tolerance (S[itol])
@kernel function _bs_guard_k!(S, @Const(E), ir0::Int32, ir1::Int32, ixm::Int32, itol::Int32, iflag::Int32)
    @inbounds begin
        r0 = E[ir0]; r1 = S[ir1]; xm = S[ixm]
        ok = isfinite(r1) && xm < 1.0f8 && (r1 <= r0 * 1.001f0 || r1 <= S[itol])
        S[iflag] = ok ? 1.0f0 : 0.0f0
    end
end
# the explicit defect of the corrected φ: q = (rhs − Lφ)(pool, Dirichlet ring) − L x (the guard's measure; recomputing
# the entry defect avoids keeping a copy of it)
@kernel function _bs_defect_x_k!(q, @Const(phi), @Const(rhs), @Const(live_d), @Const(nbr), @Const(x), B::Int32, ng::Int32,
                                 nd::Int32, stride::Int32)
    t = @index(Global)
    b, i, j, k = _bs_cell(t, B)
    @inbounds begin
        slot = live_d[b]
        idx = (slot - Int32(1)) * stride + _lidx(i + ng, j + ng, k + ng, nd)
        s = 0.0f0
        for f in Int32(1):Int32(6)
            g = _bs_nb(nbr, b, i, j, k, B, f)
            if g == Int32(0)
                o = f == Int32(1) ? -Int32(1) : f == Int32(2) ? Int32(1) : f == Int32(3) ? -nd :
                    f == Int32(4) ? nd : f == Int32(5) ? -nd * nd : nd * nd
                s += phi[idx + o]
            else
                g0 = g - Int32(1); bb = g0 ÷ (B * B * B) + Int32(1); cc = g0 % (B * B * B)
                s += phi[(live_d[bb] - Int32(1)) * stride + _lidx(cc % B + ng, (cc ÷ B) % B + ng, cc ÷ (B * B) + ng, nd)]
            end
        end
        q[t] = (rhs[idx] - (s - 6.0f0 * phi[idx])) - (_bs_sum6(x, nbr, b, i, j, k, B) - 6.0f0 * x[t])
    end
end
# stationary iteration: x += z, r −= L z
@kernel function _bs_stat_k!(x, r, @Const(z), @Const(nbr), B::Int32)
    t = @index(Global)
    b, i, j, k = _bs_cell(t, B)
    @inbounds begin
        x[t] += z[t]
        r[t] -= _bs_sum6(z, nbr, b, i, j, k, B) - 6.0f0 * z[t]
    end
end

# ── device hierarchy ──────────────────────────────────────────────────────────────────────────────────────────────────
# M13: the coarse work vectors (e, et, r) and Galerkin coefficients (D, wx, wy, wz) of the hierarchy's levels are 7 × 64 f32 per fine block (1.8 KB/block,
# 2 GiB at 1 M blocks).  A SHARED hierarchy (streamed levels: one solve at a time) keeps only its topology tables; the vectors come from ONE
# per-backend scratch, sized by the largest level, and the coefficients are recomputed (the same kernels on the same topology: bitwise) at each solve.
const _BSMG_COARSE = Dict{Any,Vector{Any}}()
"BAM_STREAM_MG_SHARED (default 1): streamed levels share the coarse MG vectors and recompute the Galerkin coefficients per solve."
_bsmg_shared_on() = get(ENV, "BAM_STREAM_MG_SHARED", "1") == "1"
function _bs_coarse_scratch(be, ns::Vector{Int}, et::Bool)
    v = get!(() -> Any[], _BSMG_COARSE, be)
    while length(v) < length(ns); push!(v, nothing); end
    for (k, n) in enumerate(ns)
        cur = v[k]
        (cur !== nothing && cur.n >= n) && continue
        cur = nothing; v[k] = nothing                 # free the old set before allocating the new one
        z() = device_zeros(be, Float32, (n,))
        v[k] = (; n, e = z(), et = et ? z() : nothing, r = z(), D = z(), wx = z(), wy = z(), wz = z())
    end
    return v
end
"Free the shared coarse MG scratch (re-made on the next solve)."
release_bsmg_coarse!() = (empty!(_BSMG_COARSE); nothing)
"Bind a SHARED hierarchy to the coarse scratch (and recompute its Galerkin coefficients); a private hierarchy is returned as is."
function _bsmg_bind(be, H)
    H.shared || return H
    C = H.C; C3 = C^3
    sc = _bs_coarse_scratch(be, [L.n * C3 for L in H.levs], C == 4 && !(be isa KA.CPU))
    levs = Any[]
    for (k, L) in enumerate(H.levs)
        w = sc[k]; n = L.n * C3
        push!(levs, (n = L.n, nbr = L.nbr, child = L.child, up = L.up, e = view(w.e, 1:n), et = w.et === nothing ? nothing : view(w.et, 1:n),
                     r = view(w.r, 1:n), D = view(w.D, 1:n), wx = view(w.wx, 1:n), wy = view(w.wy, 1:n), wz = view(w.wz, 1:n)))
    end
    _bs_galerkin!(be, levs, H.nbr0, C)
    return merge(H, (; levs))
end
function _bs_galerkin!(be, levs, nbr0, C::Int)
    L1 = levs[1]; C3 = C^3
    _bs_gal1_k!(be)(L1.D, L1.wx, L1.wy, L1.wz, nbr0, Int32(C); ndrange = L1.n * C3)
    for k in 2:length(levs)
        Lc = levs[k]; Lf = levs[k-1]
        _bs_galc_k!(be)(Lc.D, Lc.wx, Lc.wy, Lc.wz, Lf.D, Lf.wx, Lf.wy, Lf.wz, Lc.child, Int32(C); ndrange = Lc.n * C3)
    end
    return nothing
end
function _bsmg_device(lev, hc; shared::Bool = false)
    be = lev.be; nb = hc.nb; B = hc.B; C = hc.C; C3 = C^3; n0 = nb * B^3
    z(n) = device_zeros(be, Float32, (n,))
    nbr0 = to_device(be, hc.nbr0, Int32)
    levs = Vector{Any}()
    for (k, L) in enumerate(hc.levels)
        n = L.n * C3
        shared && (push!(levs, (n = L.n, nbr = to_device(be, L.nbr, Int32),
                     child = k == 1 ? nbr0 : to_device(be, L.child, Int32),
                     up = k == 1 ? nbr0 : to_device(be, L.up, Int32))); continue)
        push!(levs, (n = L.n, nbr = to_device(be, L.nbr, Int32),
                     child = k == 1 ? nbr0 : to_device(be, L.child, Int32),
                     up = k == 1 ? nbr0 : to_device(be, L.up, Int32),      # up of level k−1's blocks (k ≥ 2)
                     e = z(n), et = (C == 4 && !(be isa KA.CPU)) ? z(n) : nothing, r = z(n), D = z(n), wx = z(n), wy = z(n), wz = z(n)))
    end
    # Galerkin coefficients (topology-only; computed once per hierarchy)
    shared || _bs_galerkin!(be, levs, nbr0, C)
    L1 = levs[1]
    S = LaggedRead(be, Float32, 16)                      # device scalars + their pinned twin
    E = LaggedRead(be, Float32, 8)                       # entry: r0∞, rhs∞, ‖rhs‖₂², ‖r0‖₂²
    R = (LaggedRead(be, Float32, 4), LaggedRead(be, Float32, 4))   # per-iteration convergence reads (ping-pong)
    return (; nb, B, C, n0, nbr0, levs, S, E, R, shared)
end

# fine-level work vectors (compact nb·B³): ONE set per backend, shared by every level (levels are solved one at a time)
# and grown to the largest level — x, r, z, p, q (+ the communication-avoiding smoother's ping-pong buffer)
const _BSMG_SCRATCH = Dict{Any,Vector{Any}}()
function _bs_scratch(be, n::Int, k::Int; exact::Bool = false)
    v = get!(() -> Any[], _BSMG_SCRATCH, be)
    for i in 1:k
        if i > length(v) || length(v[i]) < n
            # M15 (exact = streamed levels): size the vector exactly (the 1.25x growth cost 1.2 GiB at 1.2 M blocks) and return the old one to the pool first (no dead copy waits for a GC)
            i <= length(v) && exact && (_dev_free!(v[i]); v[i] = nothing)
            a = device_zeros(be, Float32, (max(n, (i <= length(v) && !exact) ? cld(5 * length(v[i]), 4) : n),))
            i > length(v) ? push!(v, a) : (v[i] = a)
        end
    end
    return ntuple(i -> view(v[i], 1:n), k)
end
"Free the block-sparse MG work vectors (they are re-allocated on the next solve)."
release_bsmg_scratch!() = (empty!(_BSMG_SCRATCH); nothing)

function _bsmg_params(nu1::Int, nu2::Int)
    ν1 = parse(Int, get(ENV, "BAM_BSMG_NU1", string(min(nu1, 2))))
    ν2 = parse(Int, get(ENV, "BAM_BSMG_NU2", string(min(nu2, 2))))
    ω0 = Float32(parse(Float64, get(ENV, "BAM_BSMG_W0", "1.6")))
    ωc = Float32(parse(Float64, get(ENV, "BAM_BSMG_WC", "1.6")))
    nbc = parse(Int, get(ENV, "BAM_BSMG_NUB", "12"))
    # CG by default; under :managed memory the stationary V-cycle (3 work vectors instead of 5: the 1.9× W-cycle measured
    # 124 s vs 172 s per root step — every GB of fresh unified pages changes the driver's eviction of the pools)
    kry = get(ENV, "BAM_BSMG_KRYLOV", memory_mode() === :managed ? "0" : "1") == "1"
    ca = get(ENV, "BAM_BSMG_CA", "1") == "1" && !(_BSMG_BE[] isa KA.CPU)
    return (; ν1, ν2, ω0, ωc, nbc, kry, ca)
end

"""
ADR-0009 S8: the MG variant of a STREAMED level (its fine work vectors are the largest resident arrays of an out-of-core
run: nb·B³ f32 each).  `BAM_STREAM_MG` = `cg` (the resident default: CG, 5 vectors + the CA temp), `stat` (stationary
V-cycle: 3 + CA temp), `stat1` (stationary, per-sweep smoothing: 3 vectors).  Default `cg`.
"""
function _bsmg_params_stream(nu1::Int, nu2::Int)
    pr = _bsmg_params(nu1, nu2)
    m = get(ENV, "BAM_STREAM_MG", "cg")
    m == "cg" && return pr
    m == "stat" && return merge(pr, (; kry = false))
    m == "stat1" && return merge(pr, (; kry = false, ca = false))
    error("BAM_STREAM_MG must be cg | stat | stat1")
end
# M13: q (the CG operator image L p) aliases the V-cycle's output buffer ze (q is dead before the V-cycle writes ze and ze is dead before q is
# rewritten: stream order), so CG needs x r z p [ze] = 4 + CA vectors, the stationary iteration x r z [ze] = 3 + CA.  Bitwise: no arithmetic changes.
# XPARK (streamed levels, CG only): x lives in pinned host memory during the iterations (cg_x is elementwise: it is applied per chunk through a
# small device staging buffer) and is uploaded once at the exit: one more compact vector less on the device.
# BAM_STREAM_MG_XPARK = auto (n >= 2^28 compact cells) | 0 | 1
function _bs_xpark(pr, n::Int)
    pr.kry || return false
    m = get(ENV, "BAM_STREAM_MG_XPARK", "auto")
    m == "0" && return false
    m == "1" && return true
    return n >= 2^28
end
_bsmg_nvec(pr, n::Int = 0, stream::Bool = false) = (pr.kry ? 4 : 3) + (pr.ca ? 1 : 0) - ((stream && _bs_xpark(pr, n)) ? 1 : 0)
"The named work vectors of one solve out of the shared scratch `sc` (x is `nothing` when parked): r zz [p] [ze] [x]."
function _bsmg_vecs(sc, pr, park::Bool)
    r = sc[1]; zz = sc[2]; i = 3
    p = nothing
    pr.kry && (p = sc[i]; i += 1)
    ze = zz
    pr.ca && (ze = sc[i]; i += 1)
    x = park ? nothing : sc[i]
    return (; x, r, zz, p = pr.kry ? p : zz, q = ze, ze)
end
"Stream-ordered (compute stream) host→device copy; the CUDA extension issues it async from pinned memory."
_bs_h2d_s!(be, d, doff::Int, h, hoff::Int, n::Int) = (n > 0 && copyto!(d, doff, h, hoff, n); nothing)
"Stream-ordered device→host copy."
_bs_d2h_s!(be, h, hoff::Int, d, doff::Int, n::Int) = (n > 0 && copyto!(h, hoff, d, doff, n); nothing)
"cg_x with the host-parked x: per chunk stage x (zero on the first iteration), x += αp, r −= αq on the chunk, write x back (stream-ordered)."
function _bs_cgx_parked!(be, xh, xs, r, p, q, Sd, n::Int, first::Bool)
    CH = length(xs)
    for t0 in 1:CH:n
        m = min(CH, n - t0 + 1); rng = t0:t0+m-1
        first ? fill!(view(xs, 1:m), 0.0f0) : _bs_h2d_s!(be, xs, 1, xh, t0, m)
        _bs_cg_x_k!(be)(view(xs, 1:m), view(r, rng), view(p, rng), view(q, rng), Sd; ndrange = m)
        _bs_d2h_s!(be, xh, t0, xs, 1, m)
    end
    return nothing
end

# one symmetric V-cycle on coarse level k (≥ 1): e_k = V(r_k) from e_k = 0; returns the buffer holding e_k
function _bsmg_vc!(be, H, k::Int, pr)
    L = H.levs[k]; C = Int32(H.C); n = L.n * H.C^3
    if k == length(H.levs)                               # coarsest: isolated C³ blocks
        nh = 2 * pr.nbc + 1
        if !(be isa KA.CPU)
            _bs_coarsest_k!(be, H.C^3)(L.e, L.r, L.D, L.wx, L.wy, L.wz, C, Int32(nh); ndrange = n)
        else
            for s in 1:nh
                _bs_relaxc_k!(be)(L.e, L.r, L.D, L.wx, L.wy, L.wz, L.nbr, Int32((s - 1) & 1), C, s == 1; ndrange = n)
            end
        end
        return L.e
    end
    ca = pr.ca && H.C == 4
    if ca                                                 # pre: R B R B … in one launch, from e = 0
        _bs_relaxc_ca_k!(be, 64)(L.e, L.e, L.r, L.D, L.wx, L.wy, L.wz, L.nbr, Int32(2pr.ν1), Int32(0), true; ndrange = n)
    else
        for s in 1:2pr.ν1
            _bs_relaxc_k!(be)(L.e, L.r, L.D, L.wx, L.wy, L.wz, L.nbr, Int32((s - 1) & 1), C, s == 1; ndrange = n)
        end
    end
    Lc = H.levs[k+1]
    _bs_restrictc_k!(be)(Lc.r, L.e, L.r, L.D, L.wx, L.wy, L.wz, L.nbr, Lc.child, C; ndrange = Lc.n * H.C^3)
    ec = _bsmg_vc!(be, H, k + 1, pr)
    _bs_prolongc_k!(be)(L.e, ec, L.D, Lc.up, pr.ωc, C; ndrange = n)
    if ca                                                 # post: B R B R … in one launch, e → et
        _bs_relaxc_ca_k!(be, 64)(L.et, L.e, L.r, L.D, L.wx, L.wy, L.wz, L.nbr, Int32(2pr.ν2), Int32(1), false; ndrange = n)
        return L.et
    end
    for s in 1:2pr.ν2
        _bs_relaxc_k!(be)(L.e, L.r, L.D, L.wx, L.wy, L.wz, L.nbr, Int32(s & 1), C, false; ndrange = n)
    end
    return L.e
end

# z = V(r) on the fine (pool) level, homogeneous Dirichlet, from z = 0; returns the buffer holding the result (z, or the
# fine temp under communication-avoiding smoothing)
function _bsmg_v0!(be, H, z, r, pr, zt)
    B = Int32(H.B); C = Int32(H.C); n = H.n0
    ca = pr.ca && H.B == 8
    if ca
        _bs_relax0_ca_k!(be, 512)(z, z, r, H.nbr0, Int32(2pr.ν1), Int32(0), true; ndrange = n)
    else
        for s in 1:2pr.ν1
            _bs_relax0_k!(be)(z, r, H.nbr0, Int32((s - 1) & 1), B, s == 1; ndrange = n)
        end
    end
    L1 = H.levs[1]
    _bs_restrict01_k!(be)(L1.r, z, r, H.nbr0, B, C; ndrange = L1.n * H.C^3)
    e1 = _bsmg_vc!(be, H, 1, pr)
    _bs_prolong10_k!(be)(z, e1, pr.ω0, B, C; ndrange = n)
    if ca
        _bs_relax0_ca_k!(be, 512)(zt, z, r, H.nbr0, Int32(2pr.ν2), Int32(1), false; ndrange = n)
        return zt
    end
    for s in 1:2pr.ν2
        _bs_relax0_k!(be)(z, r, H.nbr0, Int32(s & 1), B, false; ndrange = n)
    end
    return z
end

_bs_dot(a, b) = a * b
"""
    _bsmg_solve!(lev, l; mgeps, ncycle, nu1, nu2, eps2, εrel) -> defect∞

Block-sparse masked-MG solve of level `l` after the pre-pass of `solve_gravity_level_mg!` (rhs, Dirichlet ring,
optional interior seed in the pool).  Returns the ∞-norm defect of the corrected φ (h²-scaled), or `nothing` when the
level's topology is not supported (caller falls back to the dense solver).
"""
function _bsmg_solve!(lev, l::Int; mgeps::Real, ncycle::Int, nu1::Int, nu2::Int, periodic::Bool = true)
    be = lev.be
    H = get(lev.tabs, :bsmg, nothing)
    if H === nothing
        _t = _tic(be)
        hc = pop!(lev.tabs, :bsmg_host, nothing)
        hc === nothing && (hc = _bsmg_host(lev, periodic))
        H = hc === nothing ? false : _bsmg_device(lev, hc)
        lev.tabs[:bsmg] = H
        _toc(be, :mg_cache, lev.l, _t)
    end
    H === false && return nothing
    _BSMG_BE[] = be
    pr = _bsmg_params(nu1, nu2)
    eps2 = Float32(parse(Float64, get(ENV, "BAM_MGEPS2", "0")))
    εrel = Float32(parse(Float64, get(ENV, "BAM_MGEPSREL", "0")))
    tolmode = mgeps > 0 || eps2 > 0.0f0 || εrel > 0.0f0
    maxit = tolmode ? parse(Int, get(ENV, "BAM_MGMAXCYC", "60")) : ncycle
    B = Int32(H.B); n = H.n0
    # CG: x r z p q (+ the CA ping-pong buffer); the stationary iteration needs only x r z (+CA) — q aliases z (q is used
    # only at entry and exit, z only inside the iterations)
    nv = _bsmg_nvec(pr)
    sc = _bs_scratch(be, n, nv)
    (; x, r, zz, p, q, ze) = _bsmg_vecs(sc, pr, false)
    Sd = H.S.dev
    _BSMG_STATS[:solves] += 1
    # entry defect + norms (one read, overlapped with the speculative first iteration)
    _bs_defect_k!(be)(r, lev.phi, lev.rhs, lev.live_d, H.nbr0, B, Int32(lev.ng), Int32(lev.nd), Int32(lev.stride);
                      ndrange = n)
    Ed = H.E.dev
    _devreduce!(view(Ed, 1:1), _absfin_inf, max, r; init = 0.0f0)
    _bs_rhscopy_k!(be)(q, lev.rhs, lev.live_d, B, Int32(lev.ng), Int32(lev.nd), Int32(lev.stride); ndrange = n)
    _devreduce!(view(Ed, 2:2), abs, max, q)           # ‖rhs‖∞ over the interior cells
    if eps2 > 0.0f0
        _devreduce!(view(Ed, 3:3), abs2, +, r)
        _devreduce!(view(Ed, 4:4), abs2, +, q)
    end
    issue!(H.E)
    fill!(x, 0.0f0)
    hist = _BSMG_HIST[]
    # iteration body: CG (preconditioned by the V-cycle) or the stationary V-cycle iteration on e
    function iter!(it)
        if pr.kry
            if it == 1
                z1 = _bsmg_v0!(be, H, zz, r, pr, ze); copyto!(p, z1)
                _devreduce!(view(Sd, 1:1), _bs_dot, +, r, z1)
            end
            _bs_lap0_k!(be)(q, p, H.nbr0, B; ndrange = n)
            _devreduce!(view(Sd, 2:2), _bs_dot, +, p, q)
            _bs_cg_x_k!(be)(x, r, p, q, Sd; ndrange = n)
            z1 = _bsmg_v0!(be, H, zz, r, pr, ze)
            _devreduce!(view(Sd, 3:3), _bs_dot, +, r, z1)
            _bs_cg_p_k!(be)(p, z1, Sd; ndrange = n)
            _bs_scal_k!(be, 1)(Sd, Int32(1), Int32(3); ndrange = 1)
        else
            z1 = _bsmg_v0!(be, H, zz, r, pr, ze)
            _bs_stat_k!(be)(x, r, z1, H.nbr0, B; ndrange = n)
        end
        return nothing
    end
    function issue_conv!(it)
        R = H.R[1 + (it & 1)]
        _devreduce!(view(R.dev, 1:1), _absfin_inf, max, r; init = 0.0f0)
        eps2 > 0.0f0 && _devreduce!(view(R.dev, 2:2), abs2, +, r)
        issue!(R, it)
        return R
    end
    iter!(1)
    tolmode && (Rn = issue_conv!(1))
    e, _ = fetch!(H.E; site = :mg_bs_entry)
    r0∞ = e[1]; rhs∞ = e[2]; rhs2 = e[4]; r0_2 = e[3]
    tol = mgeps > 0 ? Float32(mgeps) * rhs∞ : 0.0f0
    tol2 = eps2 * eps2 * rhs2
    if tolmode && ((mgeps > 0 && r0∞ <= tol) || (eps2 > 0.0f0 && r0_2 <= tol2))
        _BSMG_STATS[:entry] += 1
        _mgrec!(l, rhs∞ > 0 ? Float64(r0∞ / rhs∞) : 0.0, 0, false)
        hist === nothing || push!(hist, (l, 0, r0∞, rhs∞))
        _run_copy!(be, _sib_phi(lev, periodic), lev.phi, lev.phi, lev.nd, lev.stride)
        return r0∞
    end
    conv(ri, r2i) = (mgeps > 0 && ri <= tol) || (eps2 > 0.0f0 && r2i <= tol2) || (εrel > 0.0f0 && ri <= εrel * r0∞)
    hist === nothing || push!(hist, (l, 0, r0∞, rhs∞))
    it = 1; rlast = r0∞; capped_ = false
    if tolmode
        while true
            if it < maxit                               # speculative next iteration, then the lagged test of `it`
                iter!(it + 1)
                Rnext = issue_conv!(it + 1)
            end
            v, _ = fetch!(Rn; site = :mg_bs_cycle)
            rlast = v[1]
            hist === nothing || push!(hist, (l, it, rlast, rhs∞))
            done = conv(rlast, eps2 > 0.0f0 ? v[2] : Inf32) || !isfinite(rlast)
            it < maxit || (done || (_BSMG_STATS[:capped] += 1; capped_ = true); break)
            it += 1; Rn = Rnext
            done && break                               # the speculative iteration it (now done too) is kept
        end
    else
        for i in 2:maxit; iter!(i); end
        it = maxit
    end
    _BSMG_STATS[:iters] += it
    tolmode && _mgrec!(l, rhs∞ > 0 ? Float64(rlast / rhs∞) : 0.0, it, capped_)
    # explicit defect of the correction + monotone guard (on the device), then φ += e
    _bs_defect_x_k!(be)(q, lev.phi, lev.rhs, lev.live_d, H.nbr0, x, B, Int32(lev.ng), Int32(lev.nd), Int32(lev.stride);
                        ndrange = n)                       # r0 − L e
    Sv = H.S.dev
    _devreduce!(view(Sv, 5:5), _absfin_inf, max, q; init = 0.0f0)
    _devreduce!(view(Sv, 6:6), _absfin_inf, max, x; init = 0.0f0)
    fill!(view(Sv, 8:8), tol)
    _bs_guard_k!(be, 1)(Sv, H.E.dev, Int32(1), Int32(5), Int32(6), Int32(8), Int32(9); ndrange = 1)
    _bs_apply_k!(be)(lev.phi, x, lev.live_d, Sv, Int32(9), B, Int32(lev.ng), Int32(lev.nd), Int32(lev.stride); ndrange = n)
    _run_copy!(be, _sib_phi(lev, periodic), lev.phi, lev.phi, lev.nd, lev.stride)
    if get(ENV, "BAM_BSMG_DIAG", "0") == "1" || hist !== nothing
        issue!(H.S); s, _ = fetch!(H.S; site = :mg_bs_diag)
        s[9] == 0.0f0 && (_BSMG_STATS[:revert] += 1)
        hist === nothing || push!(hist, (l, -1, s[5], rhs∞))
        return s[9] == 0.0f0 ? r0∞ : s[5]
    end
    return rlast                                        # the last convergence read (≥ the final defect, one iteration lagged)
end
@kernel function _bs_rhscopy_k!(o, @Const(rhs), @Const(live_d), B::Int32, ng::Int32, nd::Int32, stride::Int32)
    t = @index(Global)
    b, i, j, k = _bs_cell(t, B)
    @inbounds o[t] = rhs[(live_d[b] - Int32(1)) * stride + _lidx(i + ng, j + ng, k + ng, nd)]
end
