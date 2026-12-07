# per-level x comparison of two GPU-port runs with different padding (xv dumps x_c_Lxx.f32, NB = 4 ghosts) on the intersection of the two Poisson boxes shrunk by `mrg` cells per edge.
#   julia --project=../p10 cmp_pad_levels.jl <meta dir A (reference)> <xv dir A> <meta dir B> <xv dir B> [mrg=16] [lo=9] [hi=27]
# columns: level cells | slope  res_raw (rms(dB-dA)/rms(dA))  res_const (level mean of dA and of the difference removed)
using Printf, Statistics, Mmap; using Printf: @printf
include(joinpath(@__DIR__, "ics_common.jl"))
mA, xA, mB, xB = ARGS[1:4]; mrg = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 16; lo = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 9; hi = length(ARGS) >= 7 ? parse(Int, ARGS[7]) : 27
function accum(xA, xB, l, pa, pb, rb, lo_, hi_)
    sa = zeros(Threads.maxthreadid()); sb = copy(sa); saa = copy(sa); sab = copy(sa); sbb = copy(sa); nn = zeros(Int, Threads.maxthreadid())
    for c in 0:2
        A = open(io -> Mmap.mmap(io, Array{Float32,3}, (pa[3] + 8, pa[2] + 8, pa[1] + 8)), joinpath(xA, @sprintf("x_%d_L%02d.f32", c, l)))
        B = open(io -> Mmap.mmap(io, Array{Float32,3}, (pb[3] + 8, pb[2] + 8, pb[1] + 8)), joinpath(xB, @sprintf("x_%d_L%02d.f32", c, l)))
        Threads.@threads for i in lo_[1]:hi_[1]
            t = Threads.threadid()
            for j in lo_[2]:hi_[2], k in lo_[3]:hi_[3]
                a = Float64(A[k+5, j+5, i+5]); b = Float64(B[k-rb[3]+5, j-rb[2]+5, i-rb[1]+5]); sa[t] += a; sb[t] += b; saa[t] += a * a; sab[t] += a * b; sbb[t] += b * b; nn[t] += 1
            end
        end
    end
    return sum(sa), sum(sb), sum(saa), sum(sab), sum(sbb), sum(nn)
end
MA = read_m2g_meta(mA); MB = read_m2g_meta(mB); @printf("A=%s\nB=%s  (margin %d)\n", xA, xB, mrg)
for l in lo:hi
    nl = 2^l; pa = MA.lev[l].pn; pb = MB.lev[l].pn; oa = MA.lev[l].poff_abs; ob = MB.lev[l].poff_abs
    rb = ntuple(r -> l == MA.lmin ? 0 : (x = mod(ob[r] - oa[r], nl); x >= nl ÷ 2 ? x - nl : x), 3)
    m = l == MA.lmin ? 0 : mrg
    lo_ = ntuple(r -> max(0, rb[r]) + m, 3); hi_ = ntuple(r -> min(pa[r], rb[r] + pb[r]) - m - 1, 3)
    any(hi_ .< lo_) && continue
    sa, sb, saa, sab, sbb, n = accum(xA, xB, l, pa, pb, rb, lo_, hi_)
    ma = sa / n; mb = sb / n; va = saa - n * ma^2; cab = sab - n * ma * mb; dd = sbb - 2sab + saa; md = mb - ma
    @printf("L%2d %10d | %.5f %.3e %.3e\n", l, n, cab / va, sqrt(dd / saa), sqrt(max(dd - n * md^2, 0) / va))
end
