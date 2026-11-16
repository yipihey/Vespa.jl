# P15: decode a zoom-movie stream (DM, one line-of-sight axis) and render one frame per recorded tap (= one global simulation step; no interpolation between records).
# The frame is the log10 comoving surface density, composited exactly as the browser player does (S layer at the display level + exclusive layers of the coarser levels),
# sampled nearest per level on a camera that follows the halo track and zooms from the whole isolated region down to the finest level around the halo.
#   julia --project=<BlockAMR/test> render15.jl <moviedir> <halo_track.csv> <out.params.csv> [W=1920] [H=1080] [sink: - (stdout) | dir (f%05d.f32)] [maxframes]
# env: P15_W0 (initial view width, Mpc/h, 0.8), P15_W1 (final view width, 0.04), P15_EASE (smoothstep power), P15_STRIDE (use every n-th tap, 1)
# stdout / files: W*H Float32 log10(Sigma / [h Msun kpc^-2]) per frame, top row first.  The params CSV has the overlay quantities per frame.
using BlockAMR, Printf, DelimitedFiles, Statistics
const BA = BlockAMR
moviedir, trackcsv, paramcsv = ARGS[1:3]
W = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 1920; H = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 1080
sink = length(ARGS) >= 6 ? ARGS[6] : "-"; maxframes = length(ARGS) >= 7 ? parse(Int, ARGS[7]) : typemax(Int)
W0MPC = parse(Float64, get(ENV, "P15_W0", "0.80")); W1MPC = parse(Float64, get(ENV, "P15_W1", "0.040")); STRIDE = parse(Int, get(ENV, "P15_STRIDE", "1")); AX = 3
RHOM = 2.77536627e11 * 0.3099; HH = 0.67742      # P14 analysis conventions (analyze14.py)
man = read(joinpath(moviedir, "manifest.json"), String)
B = parse(Int, match(r"\"B\": (\d+)", man).captures[1]); NB = parse(Int, match(r"\"nbase\": \[(\d+)", man).captures[1]); BL = (mm = match(r"\"box_length\": ([0-9.eE+-]+)", man); mm === nothing ? 1.5 : parse(Float64, mm.captures[1]))
tls = split(man, "\"timeline\": ")[2]; trip = [parse.(Float64, replace.(split(m.captures[1], ","), "null" => "NaN")) for m in eachmatch(r"\[([^\[\]]+)\]", tls)]
A0 = trip[1][3]
idx = BA.zoommovie_read_index(moviedir); chunks = BA._zm_read_chunks(moviedir)
sel = [r for r in idx if r.kind == 1 && r.axis == AX]
isempty(sel) && error("no DM records for axis $AX")
tl = sort!(unique(r.t for r in sel)); LMAXS = maximum(r.level for r in sel)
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
st = Dict{Tuple{Int,NTuple{2,UInt128}},Matrix{Int32}}(); cache = Dict{Int,Vector{UInt8}}(); ptr = 1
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
SIG = BL * RHOM * 1e-6
function compose!(img, cu, cv, wcells)          # camera centre (cu, cv) and width wcells in level-0 cells; img is H x W (row 1 = top)
    ppc = W / wcells
    p = clamp(ceil(Int, log2(max(ppc, 1e-9)) - 0.5), 0, LMAXS)
    fill!(img, 0.0f0)
    pxl = Float64[(i - 0.5 - W / 2) / ppc + cu for i in 1:W]                 # level-0 cell coordinate of pixel centres (u)
    pyl = Float64[(H / 2 - (j - 0.5)) / ppc + cv for j in 1:H]               # row j from the top -> v increases upward
    for (key, R) in st
        l, fk = key
        l <= p || continue
        fs = B / 2.0^l                                                        # footprint edge in level-0 cells
        u0 = Float64(fk[1]) * fs; v0 = Float64(fk[2]) * fs
        (u0 + fs < pxl[1] || u0 > pxl[end] || v0 + fs < pyl[end] || v0 > pyl[1]) && continue
        plane = l < p ? 1 : 2
        i0 = max(1, searchsortedfirst(pxl, u0)); i1 = min(W, searchsortedlast(pxl, u0 + fs))
        # pyl is decreasing with j
        j0 = max(1, findfirst(<=(v0 + fs), pyl) === nothing ? 1 : findfirst(<=(v0 + fs), pyl)); j1 = min(H, findlast(>=(v0), pyl) === nothing ? 0 : findlast(>=(v0), pyl))
        for j in j0:j1
            gv = floor(Int, pyl[j] * 2.0^l) - Int(fk[2]) * B
            (0 <= gv < B) || continue
            for i in i0:i1
                gu = floor(Int, pxl[i] * 2.0^l) - Int(fk[1]) * B
                (0 <= gu < B) || continue
                c = R[plane, gv * B + gu + 1]
                c == BA.ZM_EMPTY && continue
                img[j, i] += Float32(val(c))
            end
        end
    end
    return p, ppc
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
W0c = W0MPC / BL * NB; W1c = W1MPC / BL * NB; EASE = parse(Float64, get(ENV, "P15_EASE", "1"))
smoothstep(s) = (s = clamp(s, 0, 1); s * s * (3 - 2s))
img = zeros(Float32, H, W); outimg = similar(img)
open(paramcsv, "w") do io
    println(io, "frame,t,a,z,cu,cv,width_cells,width_hMpc,ppc,level,M200_Msun,R200_hMpc,scale_px,scale_kpc")
    sinkio = sink == "-" ? stdout : nothing; sink != "-" && mkpath(sink)
    for f in 1:nf
        t = tl[f]; a = A0 * exp(t); advance!(t)
        s = nf == 1 ? 1.0 : (f - 1) / (nf - 1); e = smoothstep(s)^EASE
        wc = exp(log(W0c) * (1 - e) + log(W1c) * e)
        la = log(a); cu = interp(la, lna, cxs) * NB; cv = interp(la, lna, cys) * NB
        p, ppc = compose!(img, cu, cv, wc)
        cellpx = ppc / 2.0^p; r = cellpx > 2.5 ? round(Int, 0.5 * cellpx) : 0
        boxblur!(outimg, img, min(r, 8))
        out32 = copy(transpose(Float32.(log10.(max.(outimg .* Float32(SIG), 1.0f-30)))))      # row-major (top row first) for the raw stream
        M = interp_valid(la, lna, M200); R2 = interp_valid(la, lna, R200)
        # scale bar: a round length <= 1/4 of the width, in comoving kpc/h
        widthk = wc / NB * BL * 1e3; target = widthk / 4; ee = floor(log10(target)); mant = target / 10^ee; nice = (mant >= 5 ? 5 : mant >= 2 ? 2 : 1) * 10^ee
        @printf(io, "%d,%.6f,%.8f,%.5f,%.6f,%.6f,%.6f,%.6e,%.5f,%d,%.6e,%.6e,%.2f,%.4f\n", f, t, a, 1 / a - 1, cu, cv, wc, widthk * 1e-3, ppc, p, M, R2, nice / widthk * W, nice)
        if sink == "-"; write(stdout, out32); else; write(joinpath(sink, @sprintf("f%05d.f32", f)), out32); end
        f % 50 == 0 && (flush(io); println(stderr, "frame $f / $nf  z=$(round(1/a-1, digits=2)) level $p ppc $(round(ppc, digits=2)) footprints $(length(st))"))
    end
end
