# Task 2 driver: deep nested PANPHASIA run (a) vs small periodic sub-cube box (b).
#   julia --project=.. -t 8 deep_validate.jl LMAX TAG TFFILE [NB=64] [PATCH=96] [OUTDIR]
# Universe: L=100 Mpc/h, descriptor [Panph1,L2,(1,2,1),S1,...] (power-of-2 side => no incongruent-grid resampling),
# levelmin=7 (so PANPHASIA level == MUSIC level), zoom to LMAX with a PATCH^3 finest patch (ref_dims, padding 8).
# NOTE: write ref_center / ref_dims WITHOUT spaces: MUSIC2's std::remove_if(isspace) does not erase the tail, so
# "96, 96, 96" parses as 96,96,9696 (silent bug).
using HDF5, FFTW, Statistics, Printf, LinearAlgebra

const MUSIC = get(ENV, "MUSIC_BIN", "/zpool/nvme/data/tabel_scratch/deepzoom/p1/build-deep/MUSIC")
const CHK = get(ENV, "PANPH_CHK", "/zpool/nvme/data/tabel_scratch/deepzoom/p1/chk/chk")
const BOX = 100.0
# PANPHASIA level of a MUSIC level l (levelmin=7, side 1): UL + l  (ng = 2^l cells = 2^lextra * side)
const UL, UORG = 2, (1, 2, 1)

check_digit(lev, org, side, name) = parse(Int, readchomp(`$CHK $(@sprintf("[Panph1,L%d,(%d,%d,%d),S%d,CH-999,%s]", lev, org..., side, name))`))
function descriptor(lev, org, side, name)
    ch = check_digit(lev, org, side, name)
    @sprintf("[Panph1,L%d,(%d,%d,%d),S%d,CH%d,%s]", lev, org..., side, ch, name)
end

function write_conf(path; lmin, lmax, box, desc, tf, filename="ic.hdf5", center="0.3,0.5,0.6", dims="96,96,96", zstart=100, lpt2=false, acc="1e-5", extra="", padding=8)
    open(path, "w") do io
        println(io, "[setup]\nboxlength = $box\nzstart = $zstart\nlevelmin = $lmin\nlevelmax = $lmax\npadding = $padding")
        lmax > lmin && println(io, "ref_center = $center\nref_dims = $dims")
        println(io, "align_top = no\nbaryons = no\nuse_2LPT = $(lpt2 ? "yes" : "no")\n")
        println(io, "[cosmology]\nOmega_m = 0.3099\nOmega_L = 0.6901\nOmega_b = 0.0489\nH0 = 67.7\nsigma_8 = 0.8159\nn_s = 0.9665")
        println(io, "transfer = camb_file\ntransfer_file = $tf\n")
        println(io, "[random]\ngenerator = PANPHASIA\ndescriptor = $desc\n")
        println(io, "[output]\nformat = generic\nfilename = $filename\n")
        println(io, "[poisson]\nfft_fine = yes\naccuracy = $acc\npre_smooth = 3\npost_smooth = 3\nsmoother = gs\nlaplace_order = 6\ngrad_order = 6")
    end
end

function run_music(dir, conf; threads=16)
    cd(dir) do
        t = @elapsed run(pipeline(addenv(`/usr/bin/time -v $MUSIC $conf`, "OMP_NUM_THREADS" => string(threads)),
                                  stdout="log.txt", stderr="time.txt"))
        rss = parse(Int, match(r"Maximum resident set size \(kbytes\): (\d+)", read("time.txt", String)).captures[1]) / 1024
        return t, rss
    end
end

strip_ansi(s) = replace(s, r"\e\[[0-9;]*m" => "")

function parse_log(dir)
    s = strip_ansi(read(joinpath(dir, "log.txt"), String))
    sh = match(r"shifted by \((-?\d+), (-?\d+), (-?\d+)\)", s)
    shift = sh === nothing ? (0, 0, 0) : parse.(Int, sh.captures)
    pt = [(parse(Int, m.captures[1]), parse(Float64, m.captures[2])) for m in eachmatch(r"time for calculating PANPHASIA for level (\d+) : ([\d.]+) s", s)]
    return (shift=Tuple(shift), panph=pt)
end

"True (unshifted) absolute start index of the finest level and its size, from the HDF5 header."
function true_start(h5path, shift, lmin)
    h5open(h5path) do f
        lmax = read_attribute(f["header"], "levelmax")
        offs = [Int64.(read(f["header/grid_off_$d"])) for d in "xyz"]
        lens = [Int64.(read(f["header/grid_len_$d"])) for d in "xyz"]
        start = zeros(Int64, 3); st = [zeros(Int64, 3) for _ in lmin:lmax]
        cur = zeros(Int64, 3)
        for (ii, l) in enumerate(lmin:lmax)
            for d in 1:3
                cur[d] = l == lmin ? 0 : 2 * (cur[d] + offs[d][ii])
            end
            st[ii] = copy(cur)
        end
        s = st[end]
        tr = [mod(s[d] - shift[d] * Int64(2)^(lmax - lmin), Int64(2)^lmax) for d in 1:3]
        return tr, [lens[d][end] for d in 1:3], lmax
    end
end

function read_rho(h5path, lev; nb=4)
    h5open(h5path) do f
        a = read(f[@sprintf("level_%03d_DM_rho", lev)])
        a = permutedims(a, (3, 2, 1))           # -> [x,y,z]
        return a[nb+1:end-nb, nb+1:end-nb, nb+1:end-nb]
    end
end

hann(n) = [0.5 * (1 - cospi(2 * (i - 0.5) / n)) for i in 1:n]
function window3(a)
    n = size(a, 1); w = hann(n)
    return a .* reshape(w, n, 1, 1) .* reshape(w, 1, n, 1) .* reshape(w, 1, 1, n)
end

"remove a tensor-Legendre polynomial of total degree <= deg (least squares); stable to deg ~12"
function detrend(a, deg)
    n = size(a, 1); x = collect(range(-1, 1, length=n))
    P = zeros(n, deg + 1); P[:, 1] .= 1; deg >= 1 && (P[:, 2] .= x)
    for m in 2:deg; P[:, m+1] .= ((2m - 1) .* x .* P[:, m] .- (m - 1) .* P[:, m-1]) ./ m; end
    cols = Vector{Vector{Float64}}()
    for i in 0:deg, j in 0:deg-i, k in 0:deg-i-j
        push!(cols, vec(reshape(P[:, i+1], n, 1, 1) .* reshape(P[:, j+1], 1, n, 1) .* reshape(P[:, k+1], 1, 1, n)))
    end
    X = reduce(hcat, cols); c = X \ vec(a)
    return a .- reshape(X * c, size(a))
end

"1-C per |k| bin (units of k_f of the n^3 box) of windowed fields, plus amplitude ratio."
function spectra_compare(a, b; edges=[3, 4, 6, 8, 12, 16, 24, 32], deg=-1)
    deg >= 0 && (a = detrend(a, deg); b = detrend(b, deg))
    A = fft(window3(a)); B = fft(window3(b)); n = size(a, 1)
    kk = [min(i - 1, n - i + 1) for i in 1:n]
    kmag = [sqrt(kk[i]^2 + kk[j]^2 + kk[l]^2) for i in 1:n, j in 1:n, l in 1:n]
    rows = []
    for e in 1:length(edges)-1
        m = (kmag .>= edges[e]) .& (kmag .< edges[e+1])
        sab = sum(A[m] .* conj.(B[m])); saa = sum(abs2, A[m]); sbb = sum(abs2, B[m])
        C = abs(sab) / sqrt(saa * sbb)
        push!(rows, (kmin=edges[e], kmax=edges[e+1], n=count(m), omC=1 - C, ampratio=sqrt(sbb / saa)))
    end
    return rows
end

function main(lmax, tag, tf; nb=64, patch=96, j=4, outdir="/zpool/nvme/data/tabel_scratch/deepzoom/p1/val")
    wd = joinpath(outdir, tag); mkpath(joinpath(wd, "a")); mkpath(joinpath(wd, "b"))
    udesc = descriptor(UL, UORG, 1, "DEEPZOOM_U100")
    write_conf(joinpath(wd, "a", "a.conf"); lmin=7, lmax, box=BOX, desc=udesc, tf, dims="$patch,$patch,$patch")
    ta, rssa = run_music(joinpath(wd, "a"), "a.conf")
    lg = parse_log(joinpath(wd, "a"))
    tr, ln, lm = true_start(joinpath(wd, "a", "ic.hdf5"), lg.shift, 7)
    @printf("(a) lmax=%d wall=%.1f s maxRSS=%.0f MB; shift=%s finest true start=%s size=%s\n", lmax, ta, rssa, lg.shift, tr, ln)
    # Overlap cube inside the finest patch. The (b) descriptor lives at a COARSER PANPHASIA level than the run
    # resolution (j levels up, side nb/2^j): PANPHASIA reproduces the levels FINER than the descriptor level in any
    # enclosing cube, but the descriptor-level and coarser coefficients are specific to the cube. So (b) matches (a)
    # only for k > 2^j k_f of the nb^3 box. The cube must be aligned to 2^j cells and, since a valid descriptor is
    # "at lowest level", have an odd origin quotient in x.
    q = 2^j
    offs = Int[]
    for d in 1:3
        cands = [o for o in 0:(ln[d]-nb) if mod(tr[d] + o, q) == 0 && (d > 1 || isodd(div(tr[d] + o, q)))]
        isempty(cands) && error("no aligned cube position in patch; enlarge PATCH")
        push!(offs, cands[cld(length(cands), 2)])
    end
    off = offs
    sb = tr .+ off
    org = Tuple(div.(Int64.(UORG) .* Int64(2)^lmax .+ sb, q))
    side = nb ÷ q
    bdesc = descriptor(UL + lmax - j, org, side, "DEEPZOOM_SUB$lmax")
    lb = round(Int, log2(nb)); boxb = BOX * nb / 2.0^lmax
    @printf("(b) descriptor %s  box=%.6e Mpc/h levelmin=%d\n", bdesc, boxb, lb)
    write_conf(joinpath(wd, "b", "b.conf"); lmin=lb, lmax=lb, box=boxb, desc=bdesc, tf)
    tb, rssb = run_music(joinpath(wd, "b"), "b.conf")
    @printf("(b) wall=%.1f s maxRSS=%.0f MB\n", tb, rssb)
    ra = read_rho(joinpath(wd, "a", "ic.hdf5"), lmax)
    rb = read_rho(joinpath(wd, "b", "ic.hdf5"), lb)
    a = ra[off[1]+1:off[1]+nb, off[2]+1:off[2]+nb, off[3]+1:off[3]+nb]
    @printf("rms delta: (a) %.5e  (b) %.5e  direct corr=%.6f\n", std(a), std(rb), cor(vec(a), vec(rb)))
    for deg in (-1, 2)
        println("--- 1-C per k bin (k in units of k_f=2pi/box_b; matched regime k > $q), Hann", deg >= 0 ? " + poly deg $deg removed" : "")
        for r in spectra_compare(a, rb; deg)
            @printf("  k=[%2d,%2d) n=%6d  1-C=%.3e  amp(b/a)=%.5f\n", r.kmin, r.kmax, r.n, r.omC, r.ampratio)
        end
    end
    open(joinpath(wd, "timing.txt"), "w") do io
        println(io, "a_wall_s=$ta a_rss_MB=$rssa b_wall_s=$tb b_rss_MB=$rssb")
        for (l, t) in lg.panph; println(io, "panphasia_level $l $t"); end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(parse(Int, ARGS[1]), ARGS[2], ARGS[3]; nb=length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 64,
         patch=length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 96, j=length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 4)
end
