# Stage 1 gate (R7): block-local evaluation of the PANPHASIA cell properties (9 fields: p000..p111 + independent) on arbitrary blocks equals the
# full-level evaluation bit for bit.  Full-level path = cell_fields!(F, e, g, x0, sx) (x-slabs of MUSIC's padded noise patch, the xruns/xeff logic),
# block path = cell_fields!(F, e, level_p, flo, fm) at the absolute PANPHASIA coordinates (octree walk from the root, no level patch at all).
# usage: julia -t 16 --project=<env with Panphasia> blocklocal_cells.jl <noise dir with meta.txt> <levels, e.g. 24,25,26> [nblocks=6] [B=32]
using Panphasia, KernelAbstractions, Random, Printf
const P = Panphasia
dn = ARGS[1]; levs = parse.(Int, split(ARGS[2], ",")); nbl = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 6; B = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 32
meta = P.music_meta(dn); e = P.Engine(KernelAbstractions.CPU()); Random.seed!(7)
global nbad_all = 0
for l in levs
    g = P.level_geom(meta, l); n = g.n; wr = P.wraps(g)
    sx = 2B + 3                                             # a slab of the full-level evaluation, x0 random
    x0 = rand(0:n[1]-sx)
    t0 = time(); F = [zeros(n[3], n[2], sx) for _ in 1:9]; P.cell_fields!(F, e, g, x0, sx); tf = time() - t0
    nbad = 0; ncell = 0; tb = 0.0
    for b in 1:nbl
        # block of size (B, B+odd, B) at a random (odd/even) offset inside the slab
        bx = rand(0:sx-B-1); by = rand(0:n[2]-B-2); bz = rand(0:n[3]-B-2); fm = (B, B + (b % 2), B + 1)
        flo = (P.xeff(g, 1, x0 + bx), P.xeff(g, 2, by), P.xeff(g, 3, bz))
        Fb = [zeros(fm[3], fm[2], fm[1]) for _ in 1:9]
        t1 = time(); P.cell_fields!(Fb, e, g.level_p, Tuple(Int64.(flo)), fm); tb += time() - t1
        for f in 1:9
            ref = F[f][bz+1:bz+fm[3], by+1:by+fm[2], bx+1:bx+fm[1]]
            nbad += count(Fb[f] .!== ref); ncell += length(ref)
        end
    end
    global nbad_all += nbad
    @printf("L%d (level_p %d, patch %s, wraps %s): slab %d x %d x %d full-level %.1f s; %d blocks (%d^3+) %.1f s; cells compared %d x 9, mismatching bit patterns: %d\n", l, g.level_p, string(n), string(wr), n[3], n[2], sx, tf, nbl, B, tb, ncell, nbad)
end
println(nbad_all == 0 ? "STAGE1-CELLS PASS" : "STAGE1-CELLS FAIL")
