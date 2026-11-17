# P17: render15.jl + a seam- and artefact-free SPLAT composite (P17_COMPOSITE=splat, default; 'pyramid' = the P15/P16 composite).
# P15: decode a zoom-movie stream (DM, one line-of-sight axis) and render one frame per recorded tap (= one global simulation step; no interpolation between records).
# The frame is the log10 comoving surface density, composited exactly as the browser player does (S layer at the display level + exclusive layers of the coarser levels),
# sampled nearest per level on a camera that follows the halo track and zooms from the whole isolated region down to the finest level around the halo.
#   julia --project=<BlockAMR/test> render15.jl <moviedir> <halo_track.csv> <out.params.csv> [W=1920] [H=1080] [sink: - (stdout) | dir (f%05d.f32)] [maxframes]
# env: P15_W0 (initial view width, Mpc/h, 0.8), P15_W1 (final view width, 0.04), P15_EASE (smoothstep power), P15_STRIDE (use every n-th tap, 1)
# stdout / files: W*H Float32 log10(Sigma / [h Msun kpc^-2]) per frame, top row first.  The params CSV has the overlay quantities per frame.
using BlockAMR, Printf, DelimitedFiles, Statistics
const BA = BlockAMR
moviedir, trackcsv, paramcsv = ARGS[1:3]
const W = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 1920; const H = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 1080
sink = length(ARGS) >= 6 ? ARGS[6] : "-"; maxframes = length(ARGS) >= 7 ? parse(Int, ARGS[7]) : typemax(Int)
W0MPC = parse(Float64, get(ENV, "P15_W0", "0.80")); W1MPC = parse(Float64, get(ENV, "P15_W1", "0.040")); STRIDE = parse(Int, get(ENV, "P15_STRIDE", "1")); const AX = 3
RHOM = 2.77536627e11 * 0.3099; HH = 0.67742      # P14 analysis conventions (analyze14.py)
man = read(joinpath(moviedir, "manifest.json"), String)
const B = parse(Int, match(r"\"B\": (\d+)", man).captures[1]); const NB = parse(Int, match(r"\"nbase\": \[(\d+)", man).captures[1]); const BL = (mm = match(r"\"box_length\": ([0-9.eE+-]+)", man); mm === nothing ? 1.5 : parse(Float64, mm.captures[1]))
tls = split(man, "\"timeline\": ")[2]; trip = [parse.(Float64, replace.(split(m.captures[1], ","), "null" => "NaN")) for m in eachmatch(r"\[([^\[\]]+)\]", tls)]
const A0 = trip[1][3]
idx = BA.zoommovie_read_index(moviedir); chunks = BA._zm_read_chunks(moviedir)
idx = [r for r in idx if r.chunk < length(chunks)]         # a stream still being written: only what is flushed
sel = [r for r in idx if r.kind == 1 && r.axis == AX]
isempty(sel) && error("no DM records for axis $AX")
tl = sort!(unique(r.t for r in sel)); const LMAXS = maximum(r.level for r in sel)
tl = tl[1:STRIDE:end]
# halo track (box fractions): centre c(ln a) and M200(ln a), smoothed by a moving median/mean over the 4-step cadence
tr = readdlm(trackcsv, ','; skipstart = 1)
ta = tr[:, 2]; lna = log.(ta); cx = tr[:, 4]; cy = tr[:, 5]; R200 = tr[:, 7]; M200 = tr[:, 8] .* RHOM ./ HH
function smooth(v, k); n = length(v); [mean(v[max(1, i - k):min(n, i + k)]) for i in 1:n]; end
cxs = smooth(cx, 6); cys = smooth(cy, 6)
function interp(x, xs, ys); i = searchsortedlast(xs, x); i < 1 && return ys[1]; i >= length(xs) && return ys[end]; f = (x - xs[i]) / (xs[i+1] - xs[i]); ys[i] * (1 - f) + ys[i+1] * f; end
function interp_valid(x, xs, ys)         # M200 only where defined (finite)
    ok = findall(isfinite, ys); isempty(ok) && return NaN
    x < xs[ok[1]] && return NaN; return interp(x, xs[ok], ys[ok])
end
# stream state: kind-1 axis-3 footprints, codes (planes x pixels) per (level, key)
const st = Dict{Tuple{Int,NTuple{2,UInt128}},Matrix{Int32}}(); const cache = Dict{Int,Vector{UInt8}}(); ptr = 1
function advance!(t)
    global ptr
    while ptr <= length(idx) && idx[ptr].t <= t
        r = idx[ptr]; ptr += 1
        (r.kind == 1 && r.axis == AX) || continue
        k = (r.level, r.key)
        if r.tomb; delete!(st, k); continue; end
        R = r.keyframe ? (st[k] = fill(BA.ZM_EMPTY, 6, B * B)) : st[k]
        length(cache) > 8 && !haskey(cache, r.chunk) && empty!(cache)
        data = get!(() -> BA._zm_inflate(moviedir, chunks[r.chunk+1]), cache, r.chunk)
        BA._zm_apply!(R, view(data, r.offset+1:r.offset+r.nbytes))
    end
end
val(c) = c == BA.ZM_EMPTY ? 0.0 : exp2(c / BA.ZM_STEP)
# log10 comoving surface density: D1 = ∫ rho dl (box-fraction length, rho in mean-density units) -> [rho_mean * Mpc/h] * BL -> h Msun kpc^-2  (rho_mean = RHOM h^2 Msun/Mpc^3; 1 Mpc^-2 = 1e-6 kpc^-2)
const SIG = BL * RHOM * 1e-6
# footprint extent per level (level-0 cells about the track centre is applied per frame): half-extent r_l of the region a level covers, used for the depth gating below
const LEVEXT = Dict{Int,Tuple{Float64,Float64,Float64,Float64}}()        # level -> (umin, umax, vmin, vmax) in level-0 cells
function update_extents!()
    empty!(LEVEXT)
    for ((l, fk), _) in st
        fs = B / 2.0^l; u0 = Float64(fk[1]) * fs; v0 = Float64(fk[2]) * fs
        e = get(LEVEXT, l, (Inf, -Inf, Inf, -Inf)); LEVEXT[l] = (min(e[1], u0), max(e[2], u0 + fs), min(e[3], v0), max(e[4], v0 + fs))
    end
end
# Seam-free composition (Laplacian pyramid on the subtree layers).  S_l is the whole column of the material at levels >= l at level-l pixel resolution (S_l = E_l + the 2x2 mean of the children's S_{l+1}).
#   image = (1-f) [ bilinear(S_g) + sum_{l>g} D_l ] + f [ bilinear(S_{g+1}) + sum_{l>g+1} D_l ],  D_l = S_l - (mean of its 2x2 siblings)  (zero-mean detail, nearest at level-l pixels)
# so no exclusive layer E_l (with its holes where finer levels begin) is ever interpolated and a finer region adds only detail with zero local mean: no step at tier/level boundaries.
# The base level g rises (the far-field column of the coarse tiers is dropped) only while the WHOLE screen lies inside the region of level g (half-diagonal + centre offset < GATE x the half-extent of the
# region), so the dropped column is a smooth function of position; g = 0 shows the full column through the isolated region.
const GATE_IN = parse(Float64, get(ENV, "P15_GATE_IN", "0.6")); const GATE_OUT = parse(Float64, get(ENV, "P15_GATE_OUT", "0.9")); const GATE = get(ENV, "P15_GATE", "1") == "1"
const SMOOTH = get(ENV, "P15_SMOOTH", "1") == "1"; const SIGMA = parse(Float64, get(ENV, "P15_SIGMA", "0.6")); const DLEV = parse(Int, get(ENV, "P15_DLEV", "4"))   # P16: DLEV = the level whose cell is d_0 (4 for level-25 particles, 5 for level 26)   # level-pixel sigma at levels <= 4 (spacing = cell); 2^(l-4) x that above (spacing d_0 = 2^(l-4) cells)
# dense window of the S plane of level l covering the screen: Float32 values, -1 = no footprint (EMPTY inside a footprint is 0)
function level_window(l, ulo, uhi, vlo, vhi)
    n0u = 2 * (floor(Int, ulo * 2.0^l) ÷ 2) - 2; n1u = ceil(Int, uhi * 2.0^l) + 2; n0v = 2 * (floor(Int, vlo * 2.0^l) ÷ 2) - 2; n1v = ceil(Int, vhi * 2.0^l) + 2
    nu = n1u - n0u + 1; nv = n1v - n0v + 1
    (nu * nv > 60_000_000) && return nothing
    win = fill(-1.0f0, nu, nv)
    for (key, R) in st
        key[1] == l || continue
        fk = key[2]; gu0 = Int(fk[1]) * B; gv0 = Int(fk[2]) * B
        (gu0 + B < n0u || gu0 > n1u || gv0 + B < n0v || gv0 > n1v) && continue
        for pv in 0:B-1, pu in 0:B-1
            iu = gu0 + pu - n0u + 1; iv = gv0 + pv - n0v + 1
            (1 <= iu <= nu && 1 <= iv <= nv) || continue
            win[iu, iv] = Float32(val(R[2, pv * B + pu + 1]))
        end
    end
    return (win, n0u, n0v)
end
function smooth_valid(win, sig)       # Gaussian (sigma in level pixels) on the valid pixels (no-footprint pixels carry no weight): the NGP deposit of ~1 particle per cell is shot-noise limited; sigma ~ half the particle spacing
    nu, nv = size(win); sig <= 0.05 && return win
    r = max(1, ceil(Int, 2.5 * sig)); k = Float32[exp(-0.5 * (d / sig)^2) for d in -r:r]
    tmp = similar(win); out = similar(win); cnt = similar(win)
    @inbounds for j in 1:nv, i in 1:nu                       # pass 1 along u: tmp = sum k*v*valid, cnt = sum k*valid
        if win[i, j] < 0; tmp[i, j] = -1.0f0; cnt[i, j] = 0.0f0; continue; end
        a = 0.0f0; w = 0.0f0
        for d in -r:r; ii = i + d; (1 <= ii <= nu) || continue; x = win[ii, j]; x < 0 && continue; a += k[d+r+1] * x; w += k[d+r+1]; end
        tmp[i, j] = a / w
    end
    @inbounds for j in 1:nv, i in 1:nu
        if win[i, j] < 0; out[i, j] = -1.0f0; continue; end
        a = 0.0f0; w = 0.0f0
        for d in -r:r; jj = j + d; (1 <= jj <= nv) || continue; x = tmp[i, jj]; x < 0 && continue; a += k[d+r+1] * x; w += k[d+r+1]; end
        out[i, j] = a / w
    end
    return out
end
function add_base!(img, win, n0u, n0v, l, pxl, pyl, wgt)        # + wgt * bilinear(S_l) (normalised over valid neighbours); the pixel containing the point must be inside a footprint
    nu, nv = size(win); sc = 2.0^l
    @inbounds for j in 1:H
        fv = pyl[j] * sc - 0.5 - n0v; iv = floor(Int, fv); tv = fv - iv; iv += 1
        for i in 1:W
            fu = pxl[i] * sc - 0.5 - n0u; iu = floor(Int, fu); tu = fu - iu; iu += 1
            cu_ = clamp(round(Int, fu) + 1, 1, nu); cv_ = clamp(round(Int, fv) + 1, 1, nv)
            win[cu_, cv_] < 0 && continue
            acc = 0.0f0; ws = 0.0f0
            for (du, wu) in ((0, 1 - tu), (1, tu)), (dv, wv) in ((0, 1 - tv), (1, tv))
                a_ = iu + du; b_ = iv + dv
                (1 <= a_ <= nu && 1 <= b_ <= nv) || continue
                x = win[a_, b_]; x < 0 && continue
                ww = Float32(wu * wv); acc += ww * x; ws += ww
            end
            ws > 0 && (img[j, i] += Float32(wgt) * acc / ws)
        end
    end
end
function detail_window(win)             # D = S - mean of the 2x2 siblings (zero-mean detail); NaN where the block is not entirely inside a footprint
    nu, nv = size(win); D = fill(NaN32, nu, nv)
    @inbounds for j in 1:2:nv-1, i in 1:2:nu-1
        (win[i, j] < 0 || win[i+1, j] < 0 || win[i, j+1] < 0 || win[i+1, j+1] < 0) && continue
        m = 0.25f0 * (win[i, j] + win[i+1, j] + win[i, j+1] + win[i+1, j+1])
        D[i, j] = win[i, j] - m; D[i+1, j] = win[i+1, j] - m; D[i, j+1] = win[i, j+1] - m; D[i+1, j+1] = win[i+1, j+1] - m
    end
    return D
end
function add_detail!(img, D, n0u, n0v, l, pxl, pyl, wgt)       # + wgt * bilinear(D_l) (normalised over the valid neighbours; the containing pixel must be valid)
    nu, nv = size(D); sc = 2.0^l
    @inbounds for j in 1:H
        fv = pyl[j] * sc - 0.5 - n0v; iv = floor(Int, fv); tv = fv - iv; iv += 1
        for i in 1:W
            fu = pxl[i] * sc - 0.5 - n0u; iu = floor(Int, fu); tu = fu - iu; iu += 1
            cu_ = clamp(round(Int, fu) + 1, 1, nu); cv_ = clamp(round(Int, fv) + 1, 1, nv)
            isnan(D[cu_, cv_]) && continue
            acc = 0.0f0; ws = 0.0f0
            for (du, wu) in ((0, 1 - tu), (1, tu)), (dv, wv) in ((0, 1 - tv), (1, tv))
                a_ = iu + du; b_ = iv + dv
                (1 <= a_ <= nu && 1 <= b_ <= nv) || continue
                x = D[a_, b_]; isnan(x) && continue
                ww = Float32(wu * wv); acc += ww * x; ws += ww
            end
            ws > 0 && (img[j, i] += Float32(wgt) * acc / ws)
        end
    end
end
function compose!(img, cu, cv, wcells)          # camera centre (cu, cv) and width wcells in level-0 cells; img is H x W (row 1 = top)
    ppc = W / wcells
    p = clamp(ceil(Int, log2(max(ppc, 1e-9)) - 0.5), 0, LMAXS)
    fill!(img, 0.0f0); update_extents!()
    pxl = Float64[(i - 0.5 - W / 2) / ppc + cu for i in 1:W]
    pyl = Float64[(H / 2 - (j - 0.5)) / ppc + cv for j in 1:H]
    bview = 0.5 * wcells * sqrt(1 + (H / W)^2)
    g = 0.0                                          # soft base level: sum over levels 1..p of the enclosure weight (non-increasing in l because the regions nest)
    if GATE
        for l in 1:p
            haskey(LEVEXT, l) || break
            e = LEVEXT[l]; rl = 0.5 * max(e[2] - e[1], e[4] - e[3]); ctr = (0.5 * (e[1] + e[2]), 0.5 * (e[3] + e[4]))
            x = (bview + hypot(cu - ctr[1], cv - ctr[2])) / rl
            t = clamp((x - GATE_IN) / (GATE_OUT - GATE_IN), 0, 1); g += 1 - t * t * (3 - 2t)
        end
    end
    g0 = min(floor(Int, g), p); f = g - floor(g); g0 == p && (f = 0.0)
    wins = Dict{Int,Any}()
    for l in g0:p
        haskey(LEVEXT, l) || continue
        wn = level_window(l, pxl[1], pxl[end], pyl[end], pyl[1]); wn === nothing && continue
        sg = SMOOTH ? SIGMA * (l > DLEV ? 2.0^(l - DLEV) : 1.0) : 0.0; wins[l] = (smooth_valid(wn[1], sg), wn[2], wn[3])
    end
    haskey(wins, g0) || return p, ppc, 0.0
    add_base!(img, wins[g0]..., g0, pxl, pyl, 1 - f)
    f > 0 && haskey(wins, g0 + 1) && add_base!(img, wins[g0+1]..., g0 + 1, pxl, pyl, f)
    for l in g0+1:p
        haskey(wins, l) || continue
        add_detail!(img, detail_window(wins[l][1]), wins[l][2], wins[l][3], l, pxl, pyl, l == g0 + 1 ? 1 - f : 1.0)
    end
    e = get(LEVEXT, g0, (0.0, 0.0, 0.0, 0.0)); depth = 0.5 * max(e[2] - e[1], e[4] - e[3])
    return p, ppc, depth
end

# ─── P17 splat composite ──────────────────────────────────────────────────────────────────────────────────────────────────────
# Cause of the P15/P16 nested squares: the pyramid composite takes the column from bilinear(S_g0) and adds the zero-mean 2x2 details of the finer
# levels, but every level was smoothed by sigma = 0.6 d_0 (d_0 = cell of level DLEV) BEFORE the detail was taken.  At the end of the zoom the finer
# levels' details are therefore ~0 and the image is the bilinear interpolant of the level-g0..DLEV grid (23 px cells on screen): iso-contours of a
# bilinear interpolant around a peak are squares, one ring per coarse cell, and the residual 2x2 details add a square step at every finer cell.
# Fix (no level pixel is ever interpolated; level pixels are mass elements, piecewise constant on their pixel, convolved with a Gaussian):
#   Sigma = K_g0 * (S_g0 - f E_g0)  +  sum_{g0<l<=p} [ K_l * (W_l S_l) - K_{l-1} * (W_l S_l) ]
# K_l = Gaussian of sigma_l = SIGMA dx_l (SIGMA dx_SFLOOR above SFLOOR), done as 3 box passes on a k-times upsampled grid (cell <= 2 screen px), then
# bilinear on screen.  The base holds ALL the mass at the coarse kernel; each finer level only re-distributes its own subtree material from kernel l-1
# to kernel l (zero mass), so there is no double counting and no gap.  W_l = product of smooth tapers (0 at the edge of each level's footprint region,
# 1 after TAPER level pixels): splitting the material sharply at a footprint edge (sum of the exclusive layers, each at its own kernel) leaves a
# +/- ripple ring at every level boundary (seen at z = 200, where the field is smooth); the taper hands the material over gradually.
const COMPOSITE = get(ENV, "P17_COMPOSITE", "splat")
const SFLOOR = parse(Int, get(ENV, "P17_SFLOOR", "99"))       # sigma_l = SIGMA * dx_l for l <= SFLOOR, SIGMA * dx_SFLOOR above (99: fully adaptive)
function box1d!(dst, src, r, n, stride_, off)      # running mean of half-width r along one line (zero outside)
    acc = 0.0f0
    @inbounds begin
        for i in 1:min(r, n); acc += src[off + (i - 1) * stride_]; end
        for i in 1:n
            j = i + r; j <= n && (acc += src[off + (j - 1) * stride_])
            dst[off + (i - 1) * stride_] = acc / (2r + 1)
            j = i - r; j >= 1 && (acc -= src[off + (j - 1) * stride_])
        end
    end
end
function gauss3!(A, sig)                            # 3 box passes ~ Gaussian(sigma) (Wells 1986), separable, threaded
    sig < 0.3 && return A
    n1, n2 = size(A); r = max(1, round(Int, 0.5 * (sqrt(4 * sig^2 + 1) - 1)))   # 3 passes of width 2r+1: variance 3*((2r+1)^2-1)/12 = r(r+1)
    T = similar(A)
    for _ in 1:3
        Threads.@threads for j in 1:n2; box1d!(T, A, r, n1, 1, (j - 1) * n1 + 1); end
        Threads.@threads for i in 1:n1; box1d!(A, T, r, n2, n1, i); end
    end
    return A
end
function plane_window(l, pls, ulo, uhi, vlo, vhi, mrg)  # dense level-l window: sum of planes (pl => coefficient); mask = inside a footprint
    n0u = floor(Int, ulo * 2.0^l) - mrg; n1u = ceil(Int, uhi * 2.0^l) + mrg; n0v = floor(Int, vlo * 2.0^l) - mrg; n1v = ceil(Int, vhi * 2.0^l) + mrg
    nu = n1u - n0u + 1; nv = n1v - n0v + 1
    (nu * nv > 60_000_000) && return nothing
    win = zeros(Float32, nu, nv); msk = falses(nu, nv); any_ = false
    for (key, R) in st
        key[1] == l || continue
        fk = key[2]; gu0 = Int(fk[1]) * B; gv0 = Int(fk[2]) * B
        (gu0 + B < n0u || gu0 > n1u || gv0 + B < n0v || gv0 > n1v) && continue
        any_ = true
        for pv in 0:B-1, pu in 0:B-1
            iu = gu0 + pu - n0u + 1; iv = gv0 + pv - n0v + 1
            (1 <= iu <= nu && 1 <= iv <= nv) || continue
            x = 0.0
            for (pl, c) in pls; x += c * val(R[pl, pv * B + pu + 1]); end
            win[iu, iv] = Float32(x); msk[iu, iv] = true
        end
    end
    return any_ ? (win, msk, n0u, n0v) : nothing
end
function taper(msk, dt)          # smoothstep of the chessboard distance (level pixels) to the nearest pixel outside the footprints; window edges count as inside
    nu, nv = size(msk); BIG = 1 << 20; d = [msk[i, j] ? BIG : 0 for i in 1:nu, j in 1:nv]
    @inbounds for j in 1:nv, i in 1:nu                    # forward chamfer (8-neighbour, unit weights = chessboard)
        d[i, j] == 0 && continue
        m = d[i, j]; i > 1 && (m = min(m, d[i-1, j] + 1)); j > 1 && (m = min(m, d[i, j-1] + 1))
        (i > 1 && j > 1) && (m = min(m, d[i-1, j-1] + 1)); (i < nu && j > 1) && (m = min(m, d[i+1, j-1] + 1)); d[i, j] = m
    end
    @inbounds for j in nv:-1:1, i in nu:-1:1
        d[i, j] == 0 && continue
        m = d[i, j]; i < nu && (m = min(m, d[i+1, j] + 1)); j < nv && (m = min(m, d[i, j+1] + 1))
        (i < nu && j < nv) && (m = min(m, d[i+1, j+1] + 1)); (i > 1 && j < nv) && (m = min(m, d[i-1, j+1] + 1)); d[i, j] = m
    end
    w = Array{Float32}(undef, nu, nv)
    @inbounds for k in eachindex(d); s = clamp((d[k] - 0.5) / dt, 0.0, 1.0); w[k] = Float32(s * s * (3 - 2s)); end
    return w
end
sig_lev(l) = SIGMA * (l <= SFLOOR ? 1.0 : 2.0^(l - SFLOOR))     # kernel of level l, in level-l pixels
function upsample(win, k)
    nu, nv = size(win); U = Array{Float32}(undef, nu * k, nv * k)
    @inbounds Threads.@threads for jv in 1:nv * k
        for iu in 1:nu * k; U[iu, jv] = win[(iu - 1) ÷ k + 1, (jv - 1) ÷ k + 1]; end
    end
    return U
end
function sample_add!(img, U, k, n0u, n0v, l, wgt, pxl, pyl)     # img += wgt * bilinear(U) at the screen pixels
    mu, mv_ = size(U); sc = 2.0^l
    @inbounds Threads.@threads for j in 1:H
        fv = (pyl[j] * sc - n0v) * k + 0.5; iv = floor(Int, fv); tv = Float32(fv - iv)
        for i in 1:W
            fu = (pxl[i] * sc - n0u) * k + 0.5; iu = floor(Int, fu); tu = Float32(fu - iu)
            (1 <= iu < mu && 1 <= iv < mv_) || continue
            x = (1 - tu) * ((1 - tv) * U[iu, iv] + tv * U[iu, iv+1]) + tu * ((1 - tv) * U[iu+1, iv] + tv * U[iu+1, iv+1])
            img[j, i] += Float32(wgt) * x
        end
    end
end
function upfactor(l, ppc, nu, nv)
    k = max(1, ceil(Int, ppc / 2.0^l / 2))
    while nu * k * nv * k > 40_000_000 && k > 1; k -= 1; end
    return k
end
# base: the whole column of level g0 (its exclusive layer weighted 1-f) at kernel g0
function splat_base!(img, l, f, pxl, pyl, ppc)
    sg = sig_lev(l); mrg = ceil(Int, 3.5 * sg) + 2
    wn = plane_window(l, f > 0 ? ((2, 1.0), (1, -f)) : ((2, 1.0),), pxl[1], pxl[end], pyl[end], pyl[1], mrg); wn === nothing && return nothing
    win, msk, n0u, n0v = wn; k = upfactor(l, ppc, size(win)...)
    U = upsample(win, k); gauss3!(U, sg * k); sample_add!(img, U, k, n0u, n0v, l, 1.0, pxl, pyl)
    return taper(msk, 1.0)        # level g0's own footprint weight (no taper needed inside the gate)
end
# detail of level l: the subtree material W_l S_l at kernel l minus the same material at kernel l-1 (zero mass); W_l = prod of the footprint tapers
const TAPER = parse(Float64, get(ENV, "P17_TAPER", "4"))      # taper width in level-l pixels (>= 2 x the coarse kernel)
function splat_detail!(img, l, Wprev, pxl, pyl, ppc)
    sf = sig_lev(l); sc_ = 2 * sig_lev(l - 1); mrg = ceil(Int, 3.5 * sc_) + 2
    wn = plane_window(l, ((2, 1.0),), pxl[1], pxl[end], pyl[end], pyl[1], mrg); wn === nothing && return nothing
    win, msk, n0u, n0v = wn
    w = taper(msk, max(TAPER, 3 * sc_))
    if Wprev !== nothing                                 # multiply by the coarser levels' weights, sampled at this level's pixel centres
        Wp, p0u, p0v = Wprev
        @inbounds for j in axes(w, 2), i in axes(w, 1)
            iu = (n0u + i - 1) >> 1 - p0u + 1; iv = (n0v + j - 1) >> 1 - p0v + 1
            w[i, j] *= (1 <= iu <= size(Wp, 1) && 1 <= iv <= size(Wp, 2)) ? Wp[iu, iv] : 0.0f0
        end
    end
    win .*= w
    k = upfactor(l, ppc, size(win)...)
    U1 = upsample(win, k); U2 = copy(U1); gauss3!(U1, sf * k); gauss3!(U2, sc_ * k)
    U1 .-= U2; sample_add!(img, U1, k, n0u, n0v, l, 1.0, pxl, pyl)
    return (w, n0u, n0v)
end
function compose_splat!(img, cu, cv, wcells)
    ppc = W / wcells
    p = clamp(ceil(Int, log2(max(ppc, 1e-9)) - 0.5), 0, LMAXS)
    fill!(img, 0.0f0); update_extents!()
    pxl = Float64[(i - 0.5 - W / 2) / ppc + cu for i in 1:W]
    pyl = Float64[(H / 2 - (j - 0.5)) / ppc + cv for j in 1:H]
    bview = 0.5 * wcells * sqrt(1 + (H / W)^2)
    g = 0.0
    if GATE
        for l in 1:p
            haskey(LEVEXT, l) || break
            e = LEVEXT[l]; rl = 0.5 * max(e[2] - e[1], e[4] - e[3]); ctr = (0.5 * (e[1] + e[2]), 0.5 * (e[3] + e[4]))
            x = (bview + hypot(cu - ctr[1], cv - ctr[2])) / rl
            t = clamp((x - GATE_IN) / (GATE_OUT - GATE_IN), 0, 1); g += 1 - t * t * (3 - 2t)
        end
    end
    g0 = min(floor(Int, g), p); f = g - floor(g); g0 == p && (f = 0.0)
    haskey(LEVEXT, g0) && splat_base!(img, g0, f, pxl, pyl, ppc)
    Wprev = nothing
    for l in g0+1:p
        haskey(LEVEXT, l) || break
        Wprev = splat_detail!(img, l, Wprev, pxl, pyl, ppc); Wprev === nothing && break
    end
    e = get(LEVEXT, g0, (0.0, 0.0, 0.0, 0.0)); depth = 0.5 * max(e[2] - e[1], e[4] - e[3])
    return p, ppc, depth
end
function boxblur!(out, img, r)                  # separable box blur radius r (pixels) in the linear domain
    r <= 0 && (out .= img; return out)
    n1, n2 = size(img); tmp = similar(img)
    for j in 1:n1
        cs = cumsum(vcat(0.0f0, view(img, j, :)))
        for i in 1:n2; a = max(1, i - r); b = min(n2, i + r); tmp[j, i] = (cs[b+1] - cs[a]) / (b - a + 1); end
    end
    for i in 1:n2
        cs = cumsum(vcat(0.0f0, view(tmp, :, i)))
        for j in 1:n1; a = max(1, j - r); b = min(n1, j + r); out[j, i] = (cs[b+1] - cs[a]) / (b - a + 1); end
    end
    return out
end
nf = min(length(tl), maxframes)
const ONLY = Set(parse.(Int, filter(!isempty, split(get(ENV, "P17_ONLY", ""), ","))))   # render only these frames (all are still decoded)
W0c = W0MPC / BL * NB; W1c = W1MPC / BL * NB; EASE = parse(Float64, get(ENV, "P15_EASE", "1"))
smoothstep(s) = (s = clamp(s, 0, 1); s * s * (3 - 2s))
img = zeros(Float32, H, W); outimg = similar(img)
open(paramcsv, "w") do io
    println(io, "frame,t,a,z,cu,cv,width_cells,width_hMpc,ppc,level,M200_Msun,R200_hMpc,scale_px,scale_kpc,depth_kpc")
    sinkio = sink == "-" ? stdout : nothing; sink != "-" && mkpath(sink)
    for f in 1:nf
        t = tl[f]; a = A0 * exp(t); advance!(t)
        s = nf == 1 ? 1.0 : (f - 1) / (nf - 1); e = smoothstep(s)^EASE
        wc = exp(log(W0c) * (1 - e) + log(W1c) * e)
        la = log(a); cu = interp(la, lna, cxs) * NB; cv = interp(la, lna, cys) * NB
        (!isempty(ONLY) && !(f in ONLY)) && continue
        p, ppc, depth = COMPOSITE == "splat" ? compose_splat!(img, cu, cv, wc) : compose!(img, cu, cv, wc)
        cellpx = ppc / 2.0^p; r = cellpx > 2.5 ? round(Int, 0.5 * cellpx) : 0
        COMPOSITE == "splat" ? (outimg .= img) : boxblur!(outimg, img, min(r, 8))
        out32 = copy(transpose(Float32.(log10.(max.(outimg .* Float32(SIG), 1.0f-2)))))      # row-major (top row first) for the raw stream
        M = interp_valid(la, lna, M200); R2 = interp_valid(la, lna, R200)
        # scale bar: a round length <= 1/4 of the width, in comoving kpc/h
        widthk = wc / NB * BL * 1e3; target = widthk / 4; ee = floor(log10(target)); mant = target / 10^ee; nice = (mant >= 5 ? 5 : mant >= 2 ? 2 : 1) * 10^ee
        @printf(io, "%d,%.6f,%.8f,%.5f,%.6f,%.6f,%.6f,%.6e,%.5f,%d,%.6e,%.6e,%.2f,%.4f,%.3f\n", f, t, a, 1 / a - 1, cu, cv, wc, widthk * 1e-3, ppc, p, M, R2, nice / widthk * W, nice, depth / NB * BL * 1e3)
        if sink == "-"; write(stdout, out32); else; write(joinpath(sink, @sprintf("f%05d.f32", f)), out32); end
        flush(io); f % 50 == 0 && (println(stderr, "frame $f / $nf  z=$(round(1/a-1, digits=2)) level $p ppc $(round(ppc, digits=2)) footprints $(length(st))"))
    end
end
