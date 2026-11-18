using Panphasia; const P = Panphasia
N = 2^31 - 1; nt = Threads.nthreads()
chunks = collect(Iterators.partition(1:N, cld(N, 64nt)))
bad = Threads.Atomic{Int}(0); fb = Threads.Atomic{Int}(0)
t = @elapsed Threads.@threads :dynamic for c in chunks
    nb = 0
    for z in c
        u = (Float64(z) - 0.5) * P.INVMP1; a = P._m(P.TWOPI_F, u)
        nb += (P.ziv_log(u) !== P.dd_log(u)) + (P.ziv_sincos(a) !== P.dd_sincos(a))
    end
    Threads.atomic_add!(bad, nb)
end
println("ziv vs dd mismatches over all 2^31-1: ", bad[], "  (", t, " s)")
