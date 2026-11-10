# T2a shared library: field loading, parent ICs, snapshot I/O.  Requires common.jl, ZoomLPT, DiscoDJNative loaded.
const ZL = ZoomLPT
const OMEGA_M = 0.3099

function load_field()
    f = h5open(joinpath(WG, "delta_L500_N256.h5"), "r")
    δ = read(f["delta"]); close(f)
    return ZL.linear_field(δ; L = L_BOX)          # cell-centred lattice (offset 1)
end

"Parent ICs (2LPT, a_start = 1/50), optionally with the chaos-floor perturbation of the positions."
function make_ics(f; perturb::Bool = false, seed::Int = 20261110)
    x, p, V = ZL.parent_ics(f; a_start = 1 / (1 + ZSTART_PM), Omega_m = OMEGA_M, order = 2)
    if perturb
        rng = MersenneTwister(seed)
        x .+= (2 .* rand(rng, size(x)...) .- 1) .* (1e-6 * H_MESH)
    end
    return x, p, V
end

function new_sim(x, p, V)
    return ZL.PMSim(; mode = :periodic, N = NP, h = H_MESH, Ωm = OMEGA_M, x, p, V, a = 1 / (1 + ZSTART_PM),
                      fft_flags = FFTW.ESTIMATE)   # PMSim default FFTW.MEASURE picks plans by wall-clock timing => reruns differ at roundoff level
end

"Write a particle snapshot (Float32 wrapped positions [0,L) and Float32 momenta, particle order = lattice index)."
function write_snapshot(path, sim, z, step)
    h5open(path, "w") do h
        n = size(sim.x, 2)
        xs = Matrix{Float32}(undef, 3, n)
        Lf = L_BOX
        Threads.@threads for j in 1:n
            for c in 1:3
                v = sim.x[c, j]; v -= Lf * floor(v / Lf)
                xs[c, j] = Float32(v)
            end
        end
        h["pos"] = xs; h["mom"] = Float32.(sim.p)
        a = attrs(h); a["z"] = z; a["a"] = sim.a; a["step"] = step; a["L"] = L_BOX; a["N"] = NP
        a["layout"] = "pos,mom: [3, N^3], particle index e = i + N(j-1) + N^2(k-1) (lattice order); pos wrapped into [0,L) in Float32 (float32 wrap can give exactly L); mom = a^2 dx/dt (H0=1) as in ZoomLPT pm.jl"
    end
end
