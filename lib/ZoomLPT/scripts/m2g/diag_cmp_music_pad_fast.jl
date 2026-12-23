# fast (function-wrapped, type-stable) variant of cmp_music_pad.jl, particle levels only
# MUSIC-vs-MUSIC padding comparison: x (cd_x_c_Lxx.f64 dumps of two MUSIC runs with different `padding`) on the cells of the particles of a layout (ics.h5, levels lo..hi), per level.
#   julia --project=../p10 cmp_music_pad.jl <dump A (reference, larger padding)> <dump B> <layout ics.h5> <noise meta dir (shift, levelmin)> [lo=19] [hi=26]
# cell (level l) = abs index tt + shift 2^(l-lmin) (mod 2^l) - D-line offset_abs of each run; x in box units.
# res_raw = rms(xB - xA)/rms(xA) ; res_c = same after removing the level-mean of the difference (frame bulk constant) and of xA ; slope = <dB-mean,dA-mean>/<dA-mean,dA-mean>
using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "ics_common.jl"))
dirA, dirB, ics, mdir = ARGS[1:4]; lo = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 19; hi = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 26
meta = read_m2g_meta(mdir)
function dlines(dir)
    D = Dict{Tuple{String,Int},NTuple{6,Int}}()
    for l in eachline(joinpath(dir, "log.txt")); t = split(l); (length(t) >= 14 && t[1] == "D") || continue
        D[(t[2], parse(Int, t[3]))] = (parse.(Int, t[4:6])..., parse.(Int, t[11:13])...)     # nx ny nz, abs offset
    end; D
end
dA = dlines(dirA); dB = dlines(dirB); d = dense_cells(ics)
function rd(dir, tag, L, n)
    A = Array{Float64,3}(undef, n[3], n[2], n[1]); open(io -> read!(io, A), joinpath(dir, @sprintf("%s_L%02d.f64", tag, L))); A
end
@printf("A=%s\nB=%s\nlevel  cells | x: slope  res_raw  res_const-removed (3 comps pooled)\n", dirA, dirB)
function main(d, dA, dB, meta, lo, hi, dirA, dirB)
for l in lo:hi
    idx = findall(==(l), d.lev); isempty(idx) && continue; nl = 2^l; sh = [mod(meta.shift[a] * 2^(l - meta.lmin), nl) for a in 1:3]
    a_ = Float64[]; b_ = Float64[]; ncell = 0
    for c in 0:2
        ka = ("cd_x_$c", l); haskey(dA, ka) && haskey(dB, ka) || (println("L$l: no dump"); break)
        (nxa, nya, nza, oa1, oa2, oa3) = dA[ka]; (nxb, nyb, nzb, ob1, ob2, ob3) = dB[ka]
        A = rd(dirA, "cd_x_$c", l, (nxa, nya, nza)); B = rd(dirB, "cd_x_$c", l, (nxb, nyb, nzb)); cnt = 0
        for e in idx
            ab = ntuple(a -> mod(d.tt[a, e] + sh[a], nl), 3)
            ia = ntuple(r -> (x = mod(ab[r] - (oa1, oa2, oa3)[r], nl); x >= nl ÷ 2 ? x - nl : x), 3); ib = ntuple(r -> (x = mod(ab[r] - (ob1, ob2, ob3)[r], nl); x >= nl ÷ 2 ? x - nl : x), 3)
            (all(0 .<= ia .< (nxa, nya, nza)) && all(0 .<= ib .< (nxb, nyb, nzb))) || continue
            push!(a_, A[ia[3]+1, ia[2]+1, ia[1]+1]); push!(b_, B[ib[3]+1, ib[2]+1, ib[1]+1]); cnt += 1
        end
        ncell = cnt
    end
    isempty(a_) && continue
    ma = mean(a_); df = b_ .- a_; md = mean(df); ac = a_ .- ma; bc = b_ .- mean(b_)
    @printf("L%2d %8d | %.5f %.3e %.3e   (%d of %d layout cells inside both boxes)\n", l, length(a_), sum(ac .* bc) / sum(abs2, ac), sqrt(sum(abs2, df) / sum(abs2, a_)), sqrt(sum(abs2, df .- md) / sum(abs2, ac)), ncell, length(idx))
end
end
main(d, dA, dB, meta, lo, hi, dirA, dirB)
