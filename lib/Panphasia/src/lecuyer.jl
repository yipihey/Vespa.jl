# lecuyer.jl — the PANPHASIA random number generator (Jenkins & Booth 2013; ext/panphasia/generic_lecuyer.f90 of MUSIC2-deep) in exact integer
# arithmetic: the multiple recursive generator  s_n = A1 s_{n-1} + A5 s_{n-5}  mod M = 2^31 - 1  and its jump-ahead ("boost") by offset polynomials
# X^n mod (X^5 - A1 X^4 - A5).  Everything here is exact (mod-M integer arithmetic), so the order in which jumps are composed does not matter: a state
# reached by our power table is bit-identical to the one the Fortran reaches by its (ndiv * nfactor + nrem) decomposition.
#
# A state is the window of the last five outputs (w1 oldest .. w5 newest), as Rand_save / Rand_load; the next output is red(A5 w1 + A1 w5).
# A poly is the 5 coefficients (X^0 .. X^4) of an offset.

const M31 = UInt64(2147483647)
const A1 = UInt64(107374182)
const A5 = UInt64(104480)
const INVMP1 = 1.0 / 2147483647.0          # Rand: INVMP1_1 (REAL(10) = double)
const BRANCH = 1.0e-6                      # return_gaussian_array: branch

const Win = NTuple{5,UInt32}
const Poly = NTuple{5,UInt32}

"canonical residue mod 2^31-1 of t < 2^64 (two folds + one conditional subtraction: the same value as the Fortran reduce loop)"
@inline function red(t::UInt64)
    t = (t & M31) + (t >> 31)
    t = (t & M31) + (t >> 31)
    return t >= M31 ? t - M31 : t
end
@inline mulm(a::UInt32, b::UInt32) = red(UInt64(a) * UInt64(b))
@inline mulm(a::UInt64, b::UInt64) = red(a * b)

"one MRG step: (new window, output)"
@inline function mrg_next(w::Win)
    v = UInt32(red(red(A5 * UInt64(w[1])) + red(A1 * UInt64(w[5]))))
    return (w[2], w[3], w[4], w[5], v), v
end
"Rand_real1: uniform in (0,1): Z == 0 -> M, (Z - 0.5) * INVMP1"
@inline function rand_real(w::Win)
    w, z = mrg_next(w)
    zz = z == 0 ? UInt32(M31) : z
    return w, (Float64(zz) - 0.5) * INVMP1
end
"rand_real and the integer Z (1 .. M) it came from"
@inline function rand_real_z(w::Win)
    w, z = mrg_next(w)
    zz = z == 0 ? UInt32(M31) : z
    return w, (Float64(zz) - 0.5) * INVMP1, zz
end

const POLY_ONE = (UInt32(1), UInt32(0), UInt32(0), UInt32(0), UInt32(0))
const POLY_X = (UInt32(0), UInt32(1), UInt32(0), UInt32(0), UInt32(0))

"a * b mod (X^5 - A1 X^4 - A5) mod M (poly_mult)"
@inline function polymul(a::Poly, b::Poly)
    @inbounds begin
        a1, a2, a3, a4, a5 = UInt64(a[1]), UInt64(a[2]), UInt64(a[3]), UInt64(a[4]), UInt64(a[5])
        b1, b2, b3, b4, b5 = UInt64(b[1]), UInt64(b[2]), UInt64(b[3]), UInt64(b[4]), UInt64(b[5])
        c1 = red(a1 * b1)
        c2 = red(red(a1 * b2) + red(a2 * b1))
        c3 = red(red(a1 * b3) + red(a2 * b2) + red(a3 * b1))
        c4 = red(red(a1 * b4) + red(a2 * b3) + red(a3 * b2) + red(a4 * b1))
        c5 = red(red(a1 * b5) + red(a2 * b4) + red(a3 * b3) + red(a4 * b2) + red(a5 * b1))
        c6 = red(red(a2 * b5) + red(a3 * b4) + red(a4 * b3) + red(a5 * b2))
        c7 = red(red(a3 * b5) + red(a4 * b4) + red(a5 * b3))
        c8 = red(red(a4 * b5) + red(a5 * b4))
        c9 = red(a5 * b5)
        # X^k = A5 X^(k-5) + A1 X^(k-1), k = 8 .. 5 (0-based powers), highest first
        c4 = red(c4 + red(c9 * A5)); c8 = red(c8 + red(c9 * A1))
        c3 = red(c3 + red(c8 * A5)); c7 = red(c7 + red(c8 * A1))
        c2 = red(c2 + red(c7 * A5)); c6 = red(c6 + red(c7 * A1))
        c1 = red(c1 + red(c6 * A5)); c5 = red(c5 + red(c6 * A1))
    end
    return (UInt32(c1), UInt32(c2), UInt32(c3), UInt32(c4), UInt32(c5))
end
"p^n (poly_power), n >= 0"
function polypow(p::Poly, n::Integer)
    n < 0 && error("polypow: negative power")
    out = POLY_ONE; x = p; nn = BigInt(n)
    while nn > 0
        isodd(nn) && (out = polymul(out, x))
        nn >>= 1
        nn > 0 && (x = polymul(x, x))
    end
    return out
end
"Rand_boost: the window advanced by the offset polynomial p"
@inline function boost(w::Win, p::Poly)
    @inbounds begin
        e1, e2, e3, e4, e5 = UInt64(w[1]), UInt64(w[2]), UInt64(w[3]), UInt64(w[4]), UInt64(w[5])
        e6 = red(red(A1 * e5) + red(A5 * e1))
        e7 = red(red(A1 * e6) + red(A5 * e2))
        e8 = red(red(A1 * e7) + red(A5 * e3))
        e9 = red(red(A1 * e8) + red(A5 * e4))
        p1, p2, p3, p4, p5 = UInt64(p[1]), UInt64(p[2]), UInt64(p[3]), UInt64(p[4]), UInt64(p[5])
        r1 = red(red(p1 * e1) + red(p2 * e2) + red(p3 * e3) + red(p4 * e4) + red(p5 * e5))
        r2 = red(red(p1 * e2) + red(p2 * e3) + red(p3 * e4) + red(p4 * e5) + red(p5 * e6))
        r3 = red(red(p1 * e3) + red(p2 * e4) + red(p3 * e5) + red(p4 * e6) + red(p5 * e7))
        r4 = red(red(p1 * e4) + red(p2 * e5) + red(p3 * e6) + red(p4 * e7) + red(p5 * e8))
        r5 = red(red(p1 * e5) + red(p2 * e6) + red(p3 * e7) + red(p4 * e8) + red(p5 * e9))
    end
    return (UInt32(r1), UInt32(r2), UInt32(r3), UInt32(r4), UInt32(r5))
end

"""
    RNGTables

Host tables of the PANPHASIA stream (initialise_panphasia): `base` (the seeded window = level -1 start), `levstart[l+1]` (base_lev_start(l), l = 0..maxdim),
`jump[b+1]` = X^(64 * 2^b) (b = 0..3 maxdim + 2), `superjump` = X^(2^137).
"""
struct RNGTables
    base::Win
    levstart::Vector{Win}
    jump::Vector{Poly}
    superjump::Poly
end
const MAXDIM = 60
function RNGTables()
    P = (UInt32(1509238949), UInt32(2146167999), UInt32(1539340803), UInt32(1041407428), UInt32(666274987))
    w0 = (UInt32(5), UInt32(4), UInt32(3), UInt32(2), UInt32(1))
    base = boost(w0, polypow(P, 218))                          # Rand_seed(state, 218)
    jump = Vector{Poly}(undef, 3 * MAXDIM + 3)
    jump[1] = polypow(POLY_X, 64)
    for b in 2:length(jump); jump[b] = polymul(jump[b-1], jump[b-1]); end
    st = boost(base, polypow(POLY_X, 8))                       # Rand_step(state, 8): the root's 8 values come first
    levstart = Vector{Win}(undef, MAXDIM + 1)
    for l in 0:MAXDIM
        levstart[l+1] = st
        st = boost(st, jump[3l+1])                              # poweroffset(3 l) = X^(64 * 8^l)
    end
    superjump = polypow(POLY_X, BigInt(2)^137)
    t = RNGTables(base, levstart, jump, superjump)
    # initialise_panphasia's run-time test
    _, r = rand_real(levstart[35])
    abs(r - 0.828481889948473) > 1e-14 && error("Panphasia: RNG initialisation test failed ($r)")
    return t
end

"the jump polynomial X^(64 (x 4^l + y 2^l + z)) of the level-l cell (x, y, z) from the power table (indexable `jump`, 1-based)"
@inline function cell_poly(jump, l::Int, x::Int64, y::Int64, z::Int64)
    p = POLY_ONE
    b = 0
    while z != 0
        (z & 1) == 1 && (p = polymul(p, _jp(jump, b + 1)))
        z >>= 1; b += 1
    end
    b = 0
    while y != 0
        (y & 1) == 1 && (p = polymul(p, _jp(jump, b + l + 1)))
        y >>= 1; b += 1
    end
    b = 0
    while x != 0
        (x & 1) == 1 && (p = polymul(p, _jp(jump, b + 2l + 1)))
        x >>= 1; b += 1
    end
    return p
end
@inline _jp(jump::AbstractVector{Poly}, i) = @inbounds jump[i]
@inline _jp(jump::AbstractMatrix{UInt32}, i) = @inbounds (jump[1, i], jump[2, i], jump[3, i], jump[4, i], jump[5, i])
