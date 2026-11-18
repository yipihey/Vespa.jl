# octree.jl — PANPHASIA's octree of Legendre-block coefficients (Jenkins 2013, panphasia_routines.f: return_cell_props, evaluate_panphasia,
# return_gaussian_array), written so that every floating-point operation is the one the Fortran (gfortran -O3, x86-64 baseline: no FMA, no
# reassociation) performs, in the same order.  Device code uses the same functions; `_m/_a/_s` are the IEEE double mul/add/sub, overridden
# on CUDA by the non-contractable __nv_d*_rn intrinsics (ptxas would otherwise be free to fuse mul+add into fma), and `_log/_sincos` are
# glibc's log/sincos on the CPU (the libm MUSIC links) and libdevice + exception tables on the device (transcend.jl).

@inline _m(a::Float64, b::Float64) = a * b
@inline _a(a::Float64, b::Float64) = a + b
@inline _s(a::Float64, b::Float64) = a - b

"rewrite binary/n-ary + - * into left-folded _a/_s/_m calls (Fortran evaluation order, no contraction)"
macro nc(ex)
    return esc(_nc(ex))
end
function _nc(ex)
    ex isa Expr || return ex
    if ex.head == :call && ex.args[1] in (:+, :-, :*) && length(ex.args) >= 3
        f = ex.args[1] == :+ ? :_a : ex.args[1] == :- ? :_s : :_m
        acc = _nc(ex.args[2])
        for a in ex.args[3:end]; acc = Expr(:call, f, acc, _nc(a)); end
        return acc
    end
    return Expr(ex.head, map(_nc, ex.args)...)
end

const PI_F = 3.1415926535897932384
const TWOPI_F = 2.0 * PI_F
const SA1 = 0.5 * sqrt(3.0); const SA2 = 0.5
const SB1 = 0.75; const SB2 = 0.25 * sqrt(3.0); const SB3 = 0.25
const SC1 = sqrt(27.0 / 64.0); const SC2 = 0.375; const SC3 = sqrt(3.0 / 64.0); const SC4 = 0.125
const ROOT8 = sqrt(0.125)

"""
    gaussians!(g, zk, n, w, superjump, tr) -> w

return_gaussian_array: n uniforms from the window w (values below 1e-6 refined through superjumped side streams), then Box-Muller pairs.
`zk` (scratch) keeps the integer Z of each uniform (0 for refined ones) for the device exception tables; `tr` the transcendental context.
"""
@inline function gaussians!(g, zk, n::Int, w::Win, sj, tr)
    @inbounds for i in 1:n
        w, u, zz = rand_real_z(w)
        zk[i] = zz
        if u < BRANCH
            zk[i] = UInt32(0)
            u = BRANCH
            s = boost(w, sj)
            it = 0
            while true
                s, t = rand_real(s)
                it += 1
                if t < BRANCH
                    u = _m(u, BRANCH)
                    s = boost(s, sj)
                    it > 100 && break
                else
                    u = _m(u, t)
                    break
                end
            end
        end
        g[i] = u
    end
    @inbounds for i in 0:(n÷2-1)
        mag = sqrt(_m(-2.0, trlog(tr, g[2i+1], zk[2i+1])))
        ang = _m(TWOPI_F, g[2i+2])
        sn, cs = trsincos(tr, ang, zk[2i+2])
        g[2i+1] = _m(mag, cs)
        g[2i+2] = _m(mag, sn)
    end
    return w
end

"""
    evaluate!(leg, c, g)

evaluate_panphasia: the Legendre coefficients leg[j+1, i+1] (j = 4 ox + 2 oy + oz, child i = 4 lx + 2 ly + lz) of the eight children of a cell with
inherited coefficients c[1:8] and octree Gaussians g[1:56] (layer_min = 0, layer_max > level, indep_field = 1).  Uses `pos` (8 x 8) as scratch.
"""
@inline function evaluate!(leg, pos, c, g)
    @inbounds begin
        p000, p001, p010, p011, p100, p101, p110, p111 = c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8]
        # parity index p = ix + 2 iy + 4 iz (the order of the Fortran parity loops)
        # 000
        pos[1, 1] = @nc 1.0 * p000
        pos[2, 1] = @nc -1.0 * g[1]
        pos[3, 1] = @nc -1.0 * g[2]
        pos[4, 1] = @nc 1.0 * g[3]
        pos[5, 1] = @nc -1.0 * g[4]
        pos[6, 1] = @nc 1.0 * g[5]
        pos[7, 1] = @nc 1.0 * g[6]
        pos[8, 1] = @nc -1.0 * g[7]
        # 100 (ix = 1): p = 1
        pos[1, 2] = @nc SA1 * p100 - SA2 * g[8]
        pos[2, 2] = g[9]
        pos[3, 2] = g[10]
        pos[4, 2] = -g[11]
        pos[5, 2] = @nc SA2 * p100 + SA1 * g[8]
        pos[6, 2] = -g[12]
        pos[7, 2] = -g[13]
        pos[8, 2] = g[14]
        # 010 (iy = 1): p = 2
        pos[1, 3] = @nc SA1 * p010 - SA2 * g[15]
        pos[2, 3] = g[16]
        pos[3, 3] = @nc SA2 * p010 + SA1 * g[15]
        pos[4, 3] = -g[17]
        pos[5, 3] = g[18]
        pos[6, 3] = -g[19]
        pos[7, 3] = -g[20]
        pos[8, 3] = g[21]
        # 001 (iz = 1): p = 4
        pos[1, 5] = @nc SA1 * p001 - SA2 * g[22]
        pos[2, 5] = @nc SA2 * p001 + SA1 * g[22]
        pos[3, 5] = g[23]
        pos[4, 5] = -g[24]
        pos[5, 5] = g[25]
        pos[6, 5] = -g[26]
        pos[7, 5] = -g[27]
        pos[8, 5] = g[28]
        # 110: p = 3
        pos[1, 4] = @nc SB1 * p110 - SB2 * g[29] + SB3 * g[30] - SB2 * g[31]
        pos[2, 4] = -g[32]
        pos[3, 4] = @nc SB2 * p110 - SB3 * g[29] - SB2 * g[30] + SB1 * g[31]
        pos[4, 4] = g[33]
        pos[5, 4] = @nc SB2 * p110 + SB1 * g[29] + SB2 * g[30] + SB3 * g[31]
        pos[6, 4] = g[34]
        pos[7, 4] = @nc SB3 * p110 + SB2 * g[29] - SB1 * g[30] - SB2 * g[31]
        pos[8, 4] = -g[35]
        # 011: p = 6
        pos[1, 7] = @nc SB1 * p011 - SB2 * g[36] + SB3 * g[37] - SB2 * g[38]
        pos[2, 7] = @nc SB2 * p011 - SB3 * g[36] - SB2 * g[37] + SB1 * g[38]
        pos[3, 7] = @nc SB2 * p011 + SB1 * g[36] + SB2 * g[37] + SB3 * g[38]
        pos[4, 7] = @nc SB3 * p011 + SB2 * g[36] - SB1 * g[37] - SB2 * g[38]
        pos[5, 7] = -g[39]
        pos[6, 7] = g[40]
        pos[7, 7] = g[41]
        pos[8, 7] = -g[42]
        # 101: p = 5
        pos[1, 6] = @nc SB1 * p101 - SB2 * g[43] + SB3 * g[44] - SB2 * g[45]
        pos[2, 6] = @nc SB2 * p101 - SB3 * g[43] - SB2 * g[44] + SB1 * g[45]
        pos[3, 6] = -g[46]
        pos[4, 6] = g[47]
        pos[5, 6] = @nc SB2 * p101 + SB1 * g[43] + SB2 * g[44] + SB3 * g[45]
        pos[6, 6] = @nc SB3 * p101 + SB2 * g[43] - SB1 * g[44] - SB2 * g[45]
        pos[7, 6] = g[48]
        pos[8, 6] = -g[49]
        # 111: p = 7
        pos[1, 8] = @nc SC1 * p111 - SC2 * g[50] - SC2 * g[51] - SC2 * g[52] + SC3 * g[53] + SC3 * g[54] + SC3 * g[55] - SC4 * g[56]
        pos[2, 8] = @nc SC2 * p111 + SC1 * g[50] - SC2 * g[51] + SC2 * g[52] - SC3 * g[53] + SC3 * g[54] + SC4 * g[55] + SC3 * g[56]
        pos[3, 8] = @nc SC2 * p111 + SC2 * g[50] + SC1 * g[51] - SC2 * g[52] - SC3 * g[53] - SC4 * g[54] + SC3 * g[55] - SC3 * g[56]
        pos[4, 8] = @nc SC3 * p111 - SC3 * g[50] - SC3 * g[51] + SC4 * g[52] - SC1 * g[53] - SC2 * g[54] - SC2 * g[55] - SC2 * g[56]
        pos[5, 8] = @nc SC2 * p111 - SC2 * g[50] + SC2 * g[51] + SC1 * g[52] + SC4 * g[53] - SC3 * g[54] + SC3 * g[55] + SC3 * g[56]
        pos[6, 8] = @nc SC3 * p111 + SC3 * g[50] - SC4 * g[51] - SC3 * g[52] + SC2 * g[53] - SC1 * g[54] - SC2 * g[55] + SC2 * g[56]
        pos[7, 8] = @nc SC3 * p111 + SC4 * g[50] + SC3 * g[51] + SC3 * g[52] + SC2 * g[53] + SC2 * g[54] - SC1 * g[55] - SC2 * g[56]
        pos[8, 8] = @nc SC4 * p111 - SC3 * g[50] + SC3 * g[51] - SC3 * g[52] - SC2 * g[53] + SC2 * g[54] - SC2 * g[55] + SC1 * g[56]
        # reflections: temp(j, i) = sum over parities (Fortran loop order) of +-pos(j, parity)
        for i in 1:8, j in 1:8; leg[j, i] = 0.0; end
        for p in 0:7
            ix = p & 1; iy = (p >> 1) & 1; iz = p >> 2
            for icx in 0:1, icy in 0:1, icz in 0:1
                par = isodd(ix * icx + iy * icy + iz * icz)
                i = 7 - 4icx - 2icy - icz
                for j in 0:7
                    iox = j >> 2; ioy = (j >> 1) & 1; ioz = j & 1
                    neg = par ⊻ isodd(iox * icx + ioy * icy + ioz * icz)
                    v = pos[j+1, p+1]
                    leg[j+1, i+1] = _a(leg[j+1, i+1], neg ? -v : v)
                end
            end
        end
        for i in 1:8, j in 1:8; leg[j, i] = _m(leg[j, i], ROOT8); end
    end
    return leg
end

# evaluate_panphasia by coefficient row j: the eight parity components pos(j, p) (p = ix + 2 iy + 4 iz) of the positive-octant child,
# generated from evaluate! (same expressions); used by the register-resident device path.
@inline function _posrow(::Val{J}, c, g) where {J}
    @inbounds begin
        p000, p001, p010, p011, p100, p101, p110, p111 = c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8]
        if J == 0
            return ((@nc 1.0 * p000), (@nc SA1 * p100 - SA2 * g[8]), (@nc SA1 * p010 - SA2 * g[15]), (@nc SB1 * p110 - SB2 * g[29] + SB3 * g[30] - SB2 * g[31]), (@nc SA1 * p001 - SA2 * g[22]), (@nc SB1 * p101 - SB2 * g[43] + SB3 * g[44] - SB2 * g[45]), (@nc SB1 * p011 - SB2 * g[36] + SB3 * g[37] - SB2 * g[38]), (@nc SC1 * p111 - SC2 * g[50] - SC2 * g[51] - SC2 * g[52] + SC3 * g[53] + SC3 * g[54] + SC3 * g[55] - SC4 * g[56]))
        elseif J == 1
            return ((@nc -1.0 * g[1]), (g[9]), (g[16]), (-g[32]), (@nc SA2 * p001 + SA1 * g[22]), (@nc SB2 * p101 - SB3 * g[43] - SB2 * g[44] + SB1 * g[45]), (@nc SB2 * p011 - SB3 * g[36] - SB2 * g[37] + SB1 * g[38]), (@nc SC2 * p111 + SC1 * g[50] - SC2 * g[51] + SC2 * g[52] - SC3 * g[53] + SC3 * g[54] + SC4 * g[55] + SC3 * g[56]))
        elseif J == 2
            return ((@nc -1.0 * g[2]), (g[10]), (@nc SA2 * p010 + SA1 * g[15]), (@nc SB2 * p110 - SB3 * g[29] - SB2 * g[30] + SB1 * g[31]), (g[23]), (-g[46]), (@nc SB2 * p011 + SB1 * g[36] + SB2 * g[37] + SB3 * g[38]), (@nc SC2 * p111 + SC2 * g[50] + SC1 * g[51] - SC2 * g[52] - SC3 * g[53] - SC4 * g[54] + SC3 * g[55] - SC3 * g[56]))
        elseif J == 3
            return ((@nc 1.0 * g[3]), (-g[11]), (-g[17]), (g[33]), (-g[24]), (g[47]), (@nc SB3 * p011 + SB2 * g[36] - SB1 * g[37] - SB2 * g[38]), (@nc SC3 * p111 - SC3 * g[50] - SC3 * g[51] + SC4 * g[52] - SC1 * g[53] - SC2 * g[54] - SC2 * g[55] - SC2 * g[56]))
        elseif J == 4
            return ((@nc -1.0 * g[4]), (@nc SA2 * p100 + SA1 * g[8]), (g[18]), (@nc SB2 * p110 + SB1 * g[29] + SB2 * g[30] + SB3 * g[31]), (g[25]), (@nc SB2 * p101 + SB1 * g[43] + SB2 * g[44] + SB3 * g[45]), (-g[39]), (@nc SC2 * p111 - SC2 * g[50] + SC2 * g[51] + SC1 * g[52] + SC4 * g[53] - SC3 * g[54] + SC3 * g[55] + SC3 * g[56]))
        elseif J == 5
            return ((@nc 1.0 * g[5]), (-g[12]), (-g[19]), (g[34]), (-g[26]), (@nc SB3 * p101 + SB2 * g[43] - SB1 * g[44] - SB2 * g[45]), (g[40]), (@nc SC3 * p111 + SC3 * g[50] - SC4 * g[51] - SC3 * g[52] + SC2 * g[53] - SC1 * g[54] - SC2 * g[55] + SC2 * g[56]))
        elseif J == 6
            return ((@nc 1.0 * g[6]), (-g[13]), (-g[20]), (@nc SB3 * p110 + SB2 * g[29] - SB1 * g[30] - SB2 * g[31]), (-g[27]), (g[48]), (g[41]), (@nc SC3 * p111 + SC4 * g[50] + SC3 * g[51] + SC3 * g[52] + SC2 * g[53] + SC2 * g[54] - SC1 * g[55] - SC2 * g[56]))
        elseif J == 7
            return ((@nc -1.0 * g[7]), (g[14]), (g[21]), (-g[35]), (g[28]), (-g[49]), (-g[42]), (@nc SC4 * p111 - SC3 * g[50] + SC3 * g[51] - SC3 * g[52] - SC2 * g[53] + SC2 * g[54] - SC2 * g[55] + SC1 * g[56]))
        end
    end
    return ntuple(_ -> 0.0, 8)
end

"""
    cell_props_ref(tab, level_p, X, Y, Z) -> NTuple{9,Float64}

Scalar reference (CPU, no caches): the nine cell properties (cell_prop(1:9) of adv_panphasia_cell_properties) of the cell with absolute PANPHASIA
coordinates (X, Y, Z) at level `level_p`, by walking the octree from the root.
"""
function cell_props_ref(tab::RNGTables, level_p::Int, X::Int64, Y::Int64, Z::Int64; tr=LibmTr())
    g = MVector{64,Float64}(undef); zk = MVector{64,UInt32}(undef); leg = MMatrix{8,8,Float64}(undef); pos = MMatrix{8,8,Float64}(undef)
    gaussians!(g, zk, 8, tab.base, tab.superjump, tr)
    c = MVector{8,Float64}(ntuple(k -> g[k], 8))
    l = 0
    for i in 0:level_p-1
        sh = level_p - i
        xi, yi, zi = X >> sh, Y >> sh, Z >> sh
        w = boost(tab.levstart[i+1], cell_poly(tab.jump, i, xi, yi, zi))
        gaussians!(g, zk, 64, w, tab.superjump, tr)
        evaluate!(leg, pos, c, g)
        sh1 = sh - 1
        l = 4 * Int((X >> sh1) & 1) + 2 * Int((Y >> sh1) & 1) + Int((Z >> sh1) & 1)
        for j in 1:8; c[j] = leg[j, l+1]; end
    end
    return (c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], g[56+l+1])
end

"the eight children's coefficient j (child i = 4 lx + 2 ly + lz) from the parity row pr = _posrow(Val(j), ...): the Fortran's reflection sums
(starting from 0.0, parities in loop order), times sqrt(1/8)"
@generated function _reflect(::Val{J}, pr) where {J}
    iox = J >> 2; ioy = (J >> 1) & 1; ioz = J & 1
    outs = Any[]
    for i in 0:7
        icx = 1 - (i >> 2); icy = 1 - ((i >> 1) & 1); icz = 1 - (i & 1)
        acc = :(0.0)
        for p in 0:7
            ix = p & 1; iy = (p >> 1) & 1; iz = p >> 2
            neg = isodd(ix * icx + iy * icy + iz * icz) ⊻ isodd(iox * icx + ioy * icy + ioz * icz)
            acc = :(_a($acc, $(neg ? :(-pr[$(p + 1)]) : :(pr[$(p + 1)]))))
        end
        push!(outs, :(_m($acc, ROOT8)))
    end
    return :(@inbounds ($(outs...),))
end
