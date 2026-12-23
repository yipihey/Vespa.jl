using Serialization, Printf, KernelAbstractions, CUDA, Mmap, FFTW, Random, SHA, Panphasia
using HDF5
include("/home/tabel/Projects/Vespa.jl-m2g/lib/ZoomLPT/src/m2g_ic.jl"); using .M2GIC
include("/home/tabel/Projects/Vespa.jl-m2g/lib/ZoomLPT/src/m2g_sparse.jl"); using .M2GSP
include("/home/tabel/Projects/Vespa.jl-m2g/lib/ZoomLPT/src/m2g_cosmo.jl"); using .M2GCosmo
include("/home/tabel/Projects/Vespa.jl-m2g/lib/ZoomLPT/src/m2g_stream.jl"); using .M2GST
D = Serialization.deserialize(ARGS[1]); L = parse(Int, ARGS[2]); n = parse(Int, ARGS[3])
s = M2GSP.make_slev((n, n, n), 16, D[L])
itz = Int[t[3] for t in s.it]; println("L$L tiles ", length(s.it), " ghost ", length(s.gt), " z layers ", minimum(itz), ":", maximum(itz))
cnt = zeros(Int, maximum(itz) - minimum(itz) + 1); for z in itz; cnt[z-minimum(itz)+1] += 1; end
println("tiles/layer: max ", maximum(cnt), " mean ", sum(cnt) / length(cnt))
cum = cumsum(cnt)
radii = (9, 9, 8, 6, 5, 3, 2)   # d, R1, B1, R2, B2, R3, B3
for target in parse.(Int, ARGS[4:end])
    be = nothing
    tb = M2GST.make_tbplan(be, s, target, 11)
    nm = maximum(M2GST.ntile(t.ch) for t in tb.chunks)
    work = 0.0; base = 0.0; up = 0
    z0m = minimum(itz)
    for t in tb.chunks
        for r in radii
            a = max(t.z0 - r, z0m); b = min(t.z1 + r, maximum(itz))
            work += (cum[b-z0m+1] - (a > z0m ? cum[a-z0m] : 0))
        end
        a = max(t.z0, z0m); b = min(t.z1, maximum(itz)); base += length(radii) * (cum[b-z0m+1] - (a > z0m ? cum[a-z0m] : 0))
        up += length(t.ch.ia)
    end
    @printf("target %d: %d chunks, nmax %d tiles = %.1f GiB at 20 B/cell, compute overhead %.2fx, upload overhead %.2fx\n", target, length(tb.chunks), nm, nm * 4096 * 20 / 2^30, work / base, up / length(s.it))
end
