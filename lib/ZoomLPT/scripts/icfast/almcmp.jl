# IC-fast 3: per-l comparison of the table far field: ||alm_a - alm_b||_l / ||alm_b||_l (over m and the D nodes), for /far/alm and /far/alm_lattice
#   julia --project=../p10 almcmp.jl ref.h5 a.h5 [b.h5 ...]
using HDF5, Printf
lm(i) = (l = floor(Int, sqrt(i - 1)); l)
ref = h5open(ARGS[1]) do h; (read(h["far/alm"]), read(h["far/alm_lattice"])); end
for f in ARGS[2:end]
    a = h5open(f) do h; (read(h["far/alm"]), read(h["far/alm_lattice"])); end
    println("== ", f)
    for (k, nm) in ((1, "alm"), (2, "alm_lattice"))
        A = a[k]; R = ref[k]; L = lm(size(R, 1))
        s = [begin idx = [i for i in 1:size(R, 1) if lm(i) == l]; sqrt(sum(abs2, A[idx, :] .- R[idx, :]) / max(sum(abs2, R[idx, :]), 1e-300)) end for l in 0:L]
        println(rpad(nm, 12), " per-l rel: ", join([@sprintf("%d:%.1e", l, s[l+1]) for l in 0:L], " "))
    end
end
