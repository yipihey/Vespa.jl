using Panphasia, KernelAbstractions, CUDA, Printf; const P = Panphasia
be = CUDABackend(); meta = P.music_meta(ARGS[1]); g = P.level_geom(meta, 26); n = g.n[1]
e = P.Engine(be)
# leaf region of a 64-slab
rx = P.xruns(g, 1, 0, 64); flo = (rx[1][3], P.xeff(g, 2, 0), P.xeff(g, 3, 0)); fm = (64, n, n)
lo, m = P._region(flo, fm, g.level_p, g.level_p - 1)
plane = m[2] * m[3]; mx = min(m[1], P.SPLIT_CELLS[] ÷ plane)
U = CUDA.zeros(Float64, 64 * plane * mx); Zk = CUDA.zeros(UInt32, 64 * plane * mx)
ws = (redo=CUDA.zeros(UInt32, 32 * plane * mx), cnt=CUDA.zeros(UInt32, 1), nredo=P.BM_STATS.nredo, npairs=P.BM_STATS.npairs)
C = CUDA.rand(Float64, 8, m[3], m[2], m[1]); F = Tuple(CUDA.zeros(Float64, n, n, 64) for _ in 1:9)
cells = 8 * plane * mx
for it in 1:2
    t1 = CUDA.@elapsed P._draw_k!(be)(U, Zk, g.level_p - 1, lo, m, 0, mx, e.S, e.levst, e.jump, e.sj; ndrange=(cld(m[3], e.S), m[2], mx))
    t2 = CUDA.@elapsed (fill!(ws.cnt, 0); P._bm_fast_k!(be)(U, Zk, e.tr, ws.redo, ws.cnt; ndrange=32 * plane * mx))
    nr = Int(Array(ws.cnt)[1])
    t3 = CUDA.@elapsed P._bm_redo_k!(be)(U, Zk, e.tr, ws.redo; ndrange=max(nr, 1))
    t4 = CUDA.@elapsed P._evleaf_k!(be)(F, C, U, lo, m, 0, flo, fm, (0, 0, 0); ndrange=(m[3], m[2], mx))
    @printf("per fine cell (ns): draw %.2f  bm_fast %.2f  redo %.2f (%.1f %%)  eval %.2f\n", t1/cells*1e9, t2/cells*1e9, t3/cells*1e9, 100nr/(32plane*mx), t4/cells*1e9)
end
for S in (64, 128, 256)
    t1 = CUDA.@elapsed P._draw_k!(be)(U, Zk, g.level_p - 1, lo, m, 0, mx, S, e.levst, e.jump, e.sj; ndrange=(cld(m[3], S), m[2], mx))
    @printf("draw S=%d: %.2f ns/cell\n", S, t1/cells*1e9)
end
