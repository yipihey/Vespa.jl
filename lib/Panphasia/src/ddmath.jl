# ddmath.jl — correctly rounded (to ~2^-100 before rounding) log and sincos in double-double arithmetic, for the device.
#
# Why: libdevice's __nv_log / __nv_sincos differ from glibc's in the last bit for 1e-4 .. 3e-1 of PANPHASIA's inputs (sin near multiples of pi
# worst; dev/mismatch.jl), Julia's Base (msun) for 1e-4 .. 3e-2.  glibc 2.28's results are (almost always) the correctly rounded ones, so a
# double-double evaluation rounded once reproduces them; the few inputs where glibc is not correctly rounded are tabulated (exceptions.jl).
# Every operation is an explicit _m/_a/_s (round-to-nearest, never contracted) or fma, so this code gives the same bits on the CPU and the GPU.

@inline function two_sum(a::Float64, b::Float64)
    s = _a(a, b); bb = _s(s, a)
    return s, _a(_s(a, _s(s, bb)), _s(b, bb))
end
@inline function quick_two_sum(a::Float64, b::Float64)
    s = _a(a, b)
    return s, _s(b, _s(s, a))
end
@inline function two_prod(a::Float64, b::Float64)
    p = _m(a, b)
    return p, fma(a, b, -p)
end
"accurate double-double addition"
@inline function dd_add(xh, xl, yh, yl)
    s1, s2 = two_sum(xh, yh)
    t1, t2 = two_sum(xl, yl)
    s2 = _a(s2, t1)
    s1, s2 = quick_two_sum(s1, s2)
    s2 = _a(s2, t2)
    return quick_two_sum(s1, s2)
end
@inline function dd_mul(xh, xl, yh, yl)
    p, e = two_prod(xh, yh)
    e = _a(e, _a(_m(xh, yl), _m(xl, yh)))
    return quick_two_sum(p, e)
end
@inline function dd_mul_d(xh, xl, y::Float64)
    p, e = two_prod(xh, y)
    e = _a(e, _m(xl, y))
    return quick_two_sum(p, e)
end
"a / (dh + dl) as a double-double, two divisions (a, dh, dl doubles; ~2^-104 relative)"
@inline function _div_d_dd(a, dh, dl)
    q1 = a / dh
    r = _s(fma(-q1, dh, a), _m(q1, dl))
    return quick_two_sum(q1, r / dh)
end
"double-double / double-double (two Newton-like correction steps)"
@inline function dd_div(xh, xl, yh, yl)
    q1 = xh / yh
    ph, pl = dd_mul_d(yh, yl, q1)
    rh, rl = dd_add(xh, xl, -ph, -pl)
    q2 = rh / yh
    ph, pl = dd_mul_d(yh, yl, q2)
    rh, rl = dd_add(rh, rl, -ph, -pl)
    q3 = rh / yh
    qh, ql = quick_two_sum(q1, q2)
    return dd_add(qh, ql, q3, 0.0)
end

# ---- constants as double-double (from BigFloat at load time)
_ddc(x::BigFloat) = (h = Float64(x); (h, Float64(x - h)))
const _BIG = setprecision(BigFloat, 512) do
    (; ln2=_ddc(log(big(2))),
       pio2=(Float64(big(pi) / 2), Float64(big(pi) / 2 - Float64(big(pi) / 2)),
             Float64(big(pi) / 2 - Float64(big(pi) / 2) - Float64(big(pi) / 2 - Float64(big(pi) / 2))),
             Float64(big(pi) / 2 - Float64(big(pi) / 2) - Float64(big(pi) / 2 - Float64(big(pi) / 2)) -
                     Float64(big(pi) / 2 - Float64(big(pi) / 2) - Float64(big(pi) / 2 - Float64(big(pi) / 2))))),
       atanh=[_ddc(big(1) / (2k + 1)) for k in 0:22],
       sinc=[_ddc((-1)^k / factorial(big(2k + 1))) for k in 0:14],
       cosc=[_ddc((-1)^k / factorial(big(2k))) for k in 0:14])
end
const LN2H, LN2L = _BIG.ln2
const PIO2_1, PIO2_2, PIO2_3, PIO2_4 = _BIG.pio2
const ATH = Tuple(_BIG.atanh)       # 1/(2k+1)
const SNC = Tuple(_BIG.sinc)        # (-1)^k/(2k+1)!
const CSC = Tuple(_BIG.cosc)        # (-1)^k/(2k)!
const INVPIO2 = Float64(2 / big(pi))
const SQRTHALF = sqrt(0.5)

"log(x) for a positive normal double, correctly rounded except within ~2^-100 relative of a rounding boundary"
@inline function dd_log(x::Float64)
    bits = reinterpret(UInt64, x)
    e = Int((bits >> 52) & 0x7ff) - 1022                      # x = m 2^e, m in [0.5, 1)
    m = reinterpret(Float64, (bits & 0x000fffffffffffff) | 0x3fe0000000000000)
    if m < SQRTHALF
        m = _m(m, 2.0); e -= 1                                  # m in [sqrt(1/2), sqrt(2))
    end
    nh = _s(m, 1.0)                                             # exact (Sterbenz)
    dh, dl = two_sum(m, 1.0)
    sh, sl = dd_div(nh, 0.0, dh, dl)                           # s = (m-1)/(m+1), |s| <= 0.1716
    th, tl = dd_mul(sh, sl, sh, sl)                            # t = s^2 <= 0.0295
    # atanh(s)/s = sum_k t^k/(2k+1): k >= 8 in double (tail < 4e-14 relative), k <= 7 in double-double (Horner)
    q = ATH[23][1]
    @inbounds for k in 22:-1:9
        q = fma(q, th, ATH[k][1])
    end
    ph, pl = dd_mul_d(th, tl, q)                               # t * tail
    @inbounds for k in 8:-1:1
        ph, pl = dd_add(ph, pl, ATH[k][1], ATH[k][2])
        k > 1 && ((ph, pl) = dd_mul(ph, pl, th, tl))
    end
    lh, ll = dd_mul(ph, pl, sh, sl)
    lh, ll = dd_mul_d(lh, ll, 2.0)                             # log(m) = 2 s P(t)
    if e != 0
        eh, el = dd_mul_d(LN2H, LN2L, Float64(e))
        lh, ll = dd_add(eh, el, lh, ll)
    end
    return _a(lh, ll)
end

"(sin(x), cos(x)) for 0 <= x < 8 (PANPHASIA: x = 2 pi u), each correctly rounded except within ~2^-100 of a rounding boundary"
@inline function dd_sincos(x::Float64)
    k = unsafe_trunc(Int, _a(_m(x, INVPIO2), 0.5))             # nearest quadrant, r in [-pi/4 - eps, pi/4 + eps]
    fk = Float64(k)
    # r = x - k (p1 + p2 + p3 + p4), k <= 5: k p1 by two_prod; x - (k p1)_hi is exact (Sterbenz) for k >= 1
    a1, b1 = two_prod(fk, PIO2_1)
    rh = _s(x, a1); rl = 0.0
    rh, rl = dd_add(rh, rl, -b1, 0.0)
    a2, b2 = two_prod(fk, PIO2_2)
    rh, rl = dd_add(rh, rl, -a2, -b2)
    a3, b3 = two_prod(fk, PIO2_3)
    rh, rl = dd_add(rh, rl, -a3, -b3)
    rh, rl = dd_add(rh, rl, -_m(fk, PIO2_4), 0.0)
    zh, zl = dd_mul(rh, rl, rh, rl)                            # r^2 <= 0.62
    # sin r = r sum_k SNC[k] z^k ; cos r = sum_k CSC[k] z^k ; k >= 9 in double (terms < 1e-15), k <= 8 in double-double
    qs = SNC[15][1]; qc = CSC[15][1]
    @inbounds for k in 14:-1:10
        qs = fma(qs, zh, SNC[k][1]); qc = fma(qc, zh, CSC[k][1])
    end
    sh, sl = dd_mul_d(zh, zl, qs); ch, cl = dd_mul_d(zh, zl, qc)
    @inbounds for k in 9:-1:1
        sh, sl = dd_add(sh, sl, SNC[k][1], SNC[k][2]); ch, cl = dd_add(ch, cl, CSC[k][1], CSC[k][2])
        if k > 1
            sh, sl = dd_mul(sh, sl, zh, zl); ch, cl = dd_mul(ch, cl, zh, zl)
        end
    end
    sh, sl = dd_mul(sh, sl, rh, rl)
    s = _a(sh, sl); c = _a(ch, cl)
    q = k & 3
    return q == 0 ? (s, c) : q == 1 ? (c, -s) : q == 2 ? (-s, -c) : (-c, s)
end

# ---- fast paths with a rounding test (Ziv): a ~2^-62-accurate evaluation; if the rounding of hi + lo is decided by more than the error bound,
# hi is the correctly rounded value, else the full double-double evaluation above is used (~1-2 % of the calls).  Same bits as dd_log / dd_sincos
# (verified exhaustively over PANPHASIA's 2^31 inputs: dev/ziv_check.jl).
const ZIV_REL = 2.0^-60          # error bound of the fast paths, relative to |hi| (measured max 2^-63.4 log, 2^-62.5 sincos; validity verified exhaustively: dev/ziv_check.jl)

"true if hi = RN(hi + lo + d) for every |d| <= ZIV_REL |hi|"
@inline function _ziv_ok(hi::Float64, lo::Float64)
    b = reinterpret(UInt64, hi)
    ex = (b >> 52) & 0x7ff
    (ex == 0 || ex >= 0x7fe) && return false
    half = reinterpret(Float64, (ex - 0x035) << 52)                 # ulp(hi)/2 = 2^(e - 53)
    (b & 0x000fffffffffffff) == 0 && (half = _m(half, 0.5))         # hi a power of two: the ulp below is half as large
    return _a(abs(lo), _m(abs(hi), ZIV_REL)) < half
end

@noinline _dd_log_slow(x::Float64) = dd_log(x)
@noinline _dd_sincos_slow(x::Float64) = dd_sincos(x)

# ---- fast paths only, (value, ok): for the device, where a fallback inside a warp costs the whole warp the double-double path; the failing
# pairs are collected and redone in a dense second kernel (kernels.jl, _bm_fast_k! / _bm_redo_k!)
@inline function _log_hl(x::Float64)
    bits = reinterpret(UInt64, x)
    e = Int((bits >> 52) & 0x7ff) - 1022
    m = reinterpret(Float64, (bits & 0x000fffffffffffff) | 0x3fe0000000000000)
    if m < SQRTHALF
        m = _m(m, 2.0); e -= 1
    end
    nh = _s(m, 1.0)
    dh, dl = two_sum(m, 1.0)
    sh, sl = _div_d_dd(nh, dh, dl)
    t = _m(sh, sh)
    q = ATH[23][1]
    @inbounds for k in 22:-1:3
        q = fma(q, t, ATH[k][1])
    end
    th, tl = dd_mul(sh, sl, sh, sl)
    c3h, c3l = dd_mul(th, tl, sh, sl)
    t3h, t3l = dd_mul(c3h, c3l, ATH[2][1], ATH[2][2])
    tail = _m(_m(c3h, t), q)
    ph, pl = dd_add(t3h, t3l, tail, 0.0)
    ph, pl = dd_add(sh, sl, ph, pl)
    lh, ll = _m(ph, 2.0), _m(pl, 2.0)
    if e != 0
        eh, el = dd_mul_d(LN2H, LN2L, Float64(e))
        lh, ll = dd_add(eh, el, lh, ll)
    end
    return two_sum(lh, ll)
end
@inline ziv_log_fast(x::Float64) = ((hi, lo) = _log_hl(x); (hi, _ziv_ok(hi, lo)))
"log(x): the fast path if its rounding is decided, else the full double-double evaluation (= dd_log(x), exhaustively verified)"
@inline ziv_log(x::Float64) = ((h, ok) = ziv_log_fast(x); ok ? h : _dd_log_slow(x))
@inline function _sincos_hl(x::Float64)
    k = unsafe_trunc(Int, _a(_m(x, INVPIO2), 0.5))
    fk = Float64(k)
    a1, b1 = two_prod(fk, PIO2_1)
    rh = _s(x, a1); rl = 0.0
    rh, rl = dd_add(rh, rl, -b1, 0.0)
    a2, b2 = two_prod(fk, PIO2_2)
    rh, rl = dd_add(rh, rl, -a2, -b2)
    rh, rl = dd_add(rh, rl, -_m(fk, PIO2_3), 0.0)
    zh, zl = dd_mul(rh, rl, rh, rl)
    z = zh
    qs = SNC[15][1]; qc = CSC[15][1]
    @inbounds for kk in 14:-1:4
        qs = fma(qs, z, SNC[kk][1]); qc = fma(qc, z, CSC[kk][1])
    end
    # sin r = r - r^3/6 + r^5/120 + r^7 S(z)  (r^3, r^5 terms in double-double; S(z) = -1/5040 + ... in double)
    r3h, r3l = dd_mul(zh, zl, rh, rl)
    s3h, s3l = dd_mul(r3h, r3l, SNC[2][1], SNC[2][2])
    r5h, r5l = dd_mul(r3h, r3l, zh, zl)
    s5h, s5l = dd_mul(r5h, r5l, SNC[3][1], SNC[3][2])
    s7 = _m(_m(r5h, z), qs)
    sh, sl = dd_add(s5h, s5l, s7, 0.0)
    sh, sl = dd_add(s3h, s3l, sh, sl)
    sh, sl = dd_add(rh, rl, sh, sl)
    c2h, c2l = dd_mul(zh, zl, CSC[2][1], CSC[2][2])
    z2h, z2l = dd_mul(zh, zl, zh, zl)
    c4h, c4l = dd_mul(z2h, z2l, CSC[3][1], CSC[3][2])
    c6 = _m(_m(z2h, z), qc)
    ch, cl = dd_add(c4h, c4l, c6, 0.0)
    ch, cl = dd_add(c2h, c2l, ch, cl)
    ch, cl = dd_add(1.0, 0.0, ch, cl)
    s, se = two_sum(sh, sl); c, ce = two_sum(ch, cl)
    return s, se, c, ce, k
end
@inline function ziv_sincos_fast(x::Float64)
    s, se, c, ce, k = _sincos_hl(x)
    ok = _ziv_ok(s, se) & _ziv_ok(c, ce)
    q = k & 3
    r = q == 0 ? (s, c) : q == 1 ? (c, -s) : q == 2 ? (-s, -c) : (-c, s)
    return r, ok
end
"sincos(x): the fast path if decided, else dd_sincos(x)"
@inline ziv_sincos(x::Float64) = ((r, ok) = ziv_sincos_fast(x); ok ? r : _dd_sincos_slow(x))
