# GPU (DDTr/Ziv) vs CPU (glibc) PANPHASIA cell fields: all nine fields of 64^3 tiles at several levels must be bit-identical.
# usage: julia --project=../p10 test_cell_bitexact.jl <meta dir>   (GPU, run under flock)
using Printf, KernelAbstractions, CUDA, Panphasia
const P = Panphasia; dn = ARGS[1]; pm = P.music_meta(dn); ec = P.Engine(KernelAbstractions.CPU()); eg = P.Engine(CUDABackend())
nbad = 0
for l in parse.(Int, split(get(ENV, "SPOT_LEVELS", "18,22,24"), ",")), off in ((0, 0, 0), (1000, 77, 513))
    gl = P.level_geom(pm, l); n = 64
    gt = P.LevelGeom(gl.level, gl.level_p, (n, n, n), ntuple(a -> gl.rel[a] + off[a], 3), gl.abs0, gl.per)
    Fc = [zeros(Float64, n, n, n) for _ in 1:9]; P.cell_fields!(Fc, ec, gt, 0, n)
    Fg = [CUDA.zeros(Float64, n, n, n) for _ in 1:9]; P.cell_fields!(Fg, eg, gt, 0, n)
    mism = sum(count(Fc[f] .!== Array(Fg[f])) for f in 1:9); mx = maximum(maximum(abs.(Fc[f] .- Array(Fg[f]))) for f in 1:9)
    @printf("level %d offset %s: %d / %d values differ, max |diff| %.3e\n", l, string(off), mism, 9n^3, mx); global nbad += mism
end
println(nbad == 0 ? "BITEXACT PASS" : "BITEXACT FAIL ($nbad)")
