# Stage 1b (R7): the PANPHASIA noise of MUSIC (R = IFFT[sum_f K_f F_f], K_f = sinc/g Legendre-block filters) is a band-limited FFT build, so a block cannot be
# bit-identical to the full level (CPU vs GPU full builds already differ by 1e-14): this measures the block build (periodic FFT of the block + halo h, same
# kernels, same cells bit for bit) against the full-level noise: rms error of the central B^3 versus the halo h.
# usage: julia -t 16 --project=<env> blocklocal_noise.jl <noise dir> <level> [B=64] [nblocks=3]
using Panphasia, KernelAbstractions, Random, Statistics, Printf
const P = Panphasia
dn = ARGS[1]; l = parse(Int, ARGS[2]); B = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 64; nbl = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 3
meta = P.music_meta(dn); e = P.Engine(KernelAbstractions.CPU()); Random.seed!(11)
g = P.level_geom(meta, l); n = g.n[1]
t0 = time(); R = P.level_noise(e, g; storage=:device); @printf("L%d full level %d^3 noise: %.1f s, rms %.5f\n", l, n, time() - t0, std(R))
for h in (4, 8, 12, 16, 24, 32, 48, 64)
    nb = B + 2h; nb += (-nb) % 4 |> x -> mod(x, 4)       # multiple of 4
    errs = Float64[]
    for b in 1:nbl
        o = ntuple(_ -> rand(h+1:n-nb-1), 3)                 # lower corner (0-based, MUSIC x,y,z) of the box inside the level
        rel = ntuple(k -> g.rel[k] + o[k], 3)
        gb = P.LevelGeom(g.level, g.level_p, (nb, nb, nb), rel, g.abs0, g.per)
        Rb = P.level_noise(e, gb; storage=:device)           # Julia (z, y, x)
        c = (nb - B) ÷ 2
        ref = R[o[3]+c+1:o[3]+c+B, o[2]+c+1:o[2]+c+B, o[1]+c+1:o[1]+c+B]; loc = Rb[c+1:c+B, c+1:c+B, c+1:c+B]
        push!(errs, sqrt(mean(abs2, loc .- ref)) / std(ref))
    end
    @printf("halo %3d (box %3d^3, %.1fx the block volume): rms(block - full)/rms = %s\n", h, nb, (nb / B)^3, join([@sprintf("%.2e", x) for x in errs], " "))
end
