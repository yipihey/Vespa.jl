# audit_restrict: the cmp_pad_levels metric (x of two runs on the intersection of the level boxes, margin 8) resolved by
#  (a) distance (level-L cells) of the cell from the nearest face of the SMALLER (B) level-L box and
#  (b) coverage class of the cell by level L+1: covered in both / in A only / in neither.
#   julia -t 32 ar_profile.jl <dumpA> <xvA> <dumpB> <xvB> [lo=10] [hi=14]
using Printf, Mmap
include(joinpath(@__DIR__, "ar_common.jl"))
dA, xA, dB, xB = ARGS[1:4]; lo = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 10; hi = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 14
mA = meta(dA); mB = meta(dB); edges = [8, 12, 16, 24, 32, 48, 64, 96, 128, 10^6]
inb(m, l, p) = l + 1 in keys(m) && all(a -> m[l+1].p_abs[a] <= 2p[a] && 2p[a] + 1 < m[l+1].p_abs[a] + m[l+1].p_n[a], 1:3)   # p = abs level-l cell (x,y,z)
function prof(X, Y, pa, pb, oa, rb, mA, mB, l, edges)
    nb = length(edges); T = Threads.maxthreadid(); dd = zeros(nb, 3, T); aa = zeros(nb, 3, T); nn = zeros(Int, nb, 3, T)
    lo_ = max.(0, rb) .+ 8; hi_ = min.(pa, rb .+ pb) .- 9
    Threads.@threads for i in lo_[1]:hi_[1]
        t = Threads.threadid()
        for j in lo_[2]:hi_[2], k in lo_[3]:hi_[3]
            q = (i, j, k) .- rb; dist = min(q[1], pb[1] - 1 - q[1], q[2], pb[2] - 1 - q[2], q[3], pb[3] - 1 - q[3])
            b = findfirst(e -> dist < e, edges); p = (i, j, k) .+ oa
            cA = inb(mA, l, p); cB = inb(mB, l, p); cl = cA && cB ? 1 : cA ? 2 : 3
            a = Float64(X[k+5, j+5, i+5]); y = Float64(Y[k-rb[3]+5, j-rb[2]+5, i-rb[1]+5])
            dd[b, cl, t] += (y - a)^2; aa[b, cl, t] += a^2; nn[b, cl, t] += 1
        end
    end
    return dropdims(sum(dd; dims=3); dims=3), dropdims(sum(aa; dims=3); dims=3), dropdims(sum(nn; dims=3); dims=3)
end
for l in lo:hi
    pa = mA[l].p_n; pb = mB[l].p_n; oa = mA[l].p_abs; ob = mB[l].p_abs; rb = ob .- oa
    nb = length(edges); dd = zeros(nb, 3); aa = zeros(nb, 3); nn = zeros(Int, nb, 3)
    for c in 0:2
        X = open(io -> Mmap.mmap(io, Array{Float32,3}, (pa[3] + 8, pa[2] + 8, pa[1] + 8)), joinpath(xA, @sprintf("x_%d_L%02d.f32", c, l)))
        Y = open(io -> Mmap.mmap(io, Array{Float32,3}, (pb[3] + 8, pb[2] + 8, pb[1] + 8)), joinpath(xB, @sprintf("x_%d_L%02d.f32", c, l)))
        d_, a_, n_ = prof(X, Y, pa, pb, oa, rb, mA, mB, l, edges); dd .+= d_; aa .+= a_; nn .+= n_
    end
    @printf("L%d  rel rms(xB-xA)/rms(xA) by distance from the B box face [cells] and L%d coverage (both | A only | neither); total %.3e\n", l, l + 1, sqrt(sum(dd) / sum(aa)))
    for b in 1:nb
        s = [nn[b, cl] > 0 ? @sprintf("%.3e (%9d)", sqrt(dd[b, cl] / aa[b, cl]), nn[b, cl] ÷ 3) : "      -              " for cl in 1:3]
        @printf("   d < %7d : %s | %s | %s\n", edges[b], s...)
    end
end
