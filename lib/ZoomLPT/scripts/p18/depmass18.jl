# P18 step 2 (mass-drift hypothesis), deposit only: the real level-28 particles (ics.h5, a_start positions, box units of the run's top grid) deposited onto
# the NB^3 top grid R times in random particle orders, (a) the run's deposit (Float32 atomics, tile by tile as the streamed pass) and (b) TOPDEP64
# (Float32 partial grids per chunk + Float64 accumulation), against a Float64 reference (the same Float32 CIC weights summed on the host in Float64).
# Exact arithmetic gives the same total in every order: any spread of M/M_ref - 1 is the summation error the run reports as "grid mass drift".
#   julia -t 16 --project=../p10 depmass18.jl <prep dir> [R=6] [shift_cells=0.37]
using BlockAMR, CUDA, HDF5, TOML, Printf, Random, Statistics
const BA = BlockAMR
dir = ARGS[1]; R = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 6
cfg = TOML.parsefile(joinpath(dir, "run.toml")); dir = dirname(cfg["ics"]); NB = cfg["NB"]; L = cfg["L"]
CUDA.zeros(Float32, 1)
t0 = time()
x, V = h5open(joinpath(dir, "ics.h5"), "r") do h; (read(h["xrel"]), read(h["V"])); end      # (3, n) Float64 in Julia order, (n,)
n = length(V); @printf("read %d particles in %.0f s\n", n, time() - t0)
u = [Float32.(0.5 .+ x[c, :] ./ L) for c in 1:3]; x = nothing; m = Float32.(V ./ L^3); V = nothing; GC.gc()
# Float64 reference on the host (threads over z-slabs of particles is not order-safe; serial over a sorted copy is enough: ~1 min)
ref = zeros(Float64, NB^3); bad = zeros(Int32, 1)
t1 = time(); for p in 1:n; BA._cic_add!(ref, u[1][p], u[2][p], u[3][p], m[p] * Float32(NB)^3, Int32(NB), bad); end
Mref = sum(ref); @printf("Float64 reference: M = %.10e (%.0f s), bad %d, max cell %.3e of the mean (cells > 1e-3 of the max: %d)\n", Mref, time() - t1, bad[1], maximum(ref), count(>(1e-3 * maximum(ref)), ref))
TILE = 4194304
function dep!(rho, perm, top64)
    BA.TOPDEP64[] = top64; bd = CUDA.zeros(Int32, 1)
    acc = top64 ? BA._top64_begin!(rho) : (fill!(rho, 0.0f0); nothing)
    dx = CuArray{Float32}(undef, TILE); dy = similar(dx); dz = similar(dx); dm = similar(dx)
    for lo in 1:TILE:n
        hi = min(n, lo + TILE - 1); k = hi - lo + 1; ix = view(perm, lo:hi)
        copyto!(view(dx, 1:k), u[1][ix]); copyto!(view(dy, 1:k), u[2][ix]); copyto!(view(dz, 1:k), u[3][ix]); copyto!(view(dm, 1:k), m[ix])
        if top64
            BA._top64_add!(acc, rho, view(dx, 1:k), view(dy, 1:k), view(dz, 1:k), view(dm, 1:k), NB, bd)
        else
            BA._cic_top_k!(CUDABackend())(rho, view(dx, 1:k), view(dy, 1:k), view(dz, 1:k), view(dm, 1:k), Float32(NB)^3, Int32(NB), bd; ndrange = k)
        end
    end
    top64 && BA._top64_finish!(rho, acc)
    CUDA.synchronize(); return rho
end
# time the deposit kernels alone (particles already on the device: the run's cost difference)
function kern_time(top64)
    BA.TOPDEP64[] = top64; rho = CUDA.zeros(Float32, NB^3); bd = CUDA.zeros(Int32, 1); k = TILE
    dx = CuArray(u[1][1:k]); dy = CuArray(u[2][1:k]); dz = CuArray(u[3][1:k]); dm = CuArray(m[1:k]); acc = top64 ? BA._top64_begin!(rho) : nothing
    f() = top64 ? BA._top64_add!(acc, rho, dx, dy, dz, dm, NB, bd) : BA._cic_top_k!(CUDABackend())(rho, dx, dy, dz, dm, Float32(NB)^3, Int32(NB), bd; ndrange = k)
    f(); CUDA.synchronize(); t = time(); for _ in 1:20; f(); end; CUDA.synchronize(); return (time() - t) / 20 * cld(n, k)
end
rho = CUDA.zeros(Float32, NB^3); rng = MersenneTwister(28)
for top64 in (false, true)
    dm = Float64[]; cm = Float64[]
    for r in 1:R
        perm = r == 1 ? collect(1:n) : randperm(rng, n)
        h = Array(dep!(rho, perm, top64)); push!(dm, sum(Float64, h) / Mref - 1); push!(cm, maximum(abs.(h .- ref)) / maximum(ref))
    end
    @printf("%-28s M/M_ref - 1 over %d orders: %s ; spread (max - min) %.2e ; max cell error / max cell %.2e\n", top64 ? "TOPDEP64 (chunk $(BA.TOPDEP64_CHUNK[]))" : "Float32 atomics (run)", R,
            join([@sprintf("%.2e", d) for d in dm], " "), maximum(dm) - minimum(dm), maximum(cm))
end
@printf("deposit kernel time per full pass (device-resident tiles): Float32 atomics %.3f s, TOPDEP64 %.3f s\n", kern_time(false), kern_time(true))
