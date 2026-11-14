# zoommovie_demo.jl — write a small zoom movie and view it in the browser player.
#
#   julia --project=lib/BlockAMR/test lib/BlockAMR/examples/zoommovie_demo.jl <outdir> [backend]
#
# A dense, hot blob drifts across a periodic box while the refinement (3 levels)
# follows it; a particle clump rides along.  Then either
#   python3 -m http.server -d <outdir> 8000      →  http://localhost:8000/
# or open <outdir>/index.html from disk and pick the folder.
using BlockAMR
const BA = BlockAMR

outdir = length(ARGS) >= 1 ? ARGS[1] : joinpath(tempdir(), "zoommovie_demo")
BE = length(ARGS) >= 2 ? Symbol(ARGS[2]) : :cpu
BE === :cuda && @eval using CUDA
NROOT = parse(Int, get(ENV, "ZM_NROOT", "40"))
LMAX  = parse(Int, get(ENV, "ZM_LMAX", "3"))

function set_ic!(hier, l, prof)
    lev = hier.levels[l + 1]; dx = BA.level_dx(hier, l); n = lev.cap * lev.stride
    h = [zeros(n) for _ in 1:6]; γ = hier.gamma
    for s in lev.live
        m = lev.meta[s]; base = (Int(s) - 1) * lev.stride
        for k in 1:lev.B, j in 1:lev.B, i in 1:lev.B
            x = ntuple(d -> (Float64(m.origin[d]) + (i, j, k)[d] - 0.5) * dx, 3)
            ρ, u, v, w, P = prof(x)
            idx = base + ((lev.ng+k-1) * lev.nd + (lev.ng+j-1)) * lev.nd + (lev.ng+i-1) + 1
            h[1][idx] = ρ; h[2][idx] = ρ*u; h[3][idx] = ρ*v; h[4][idx] = ρ*w
            h[6][idx] = P / (γ - 1); h[5][idx] = h[6][idx] + 0.5ρ * (u^2 + v^2 + w^2)
        end
    end
    BA.encode_from_host!(lev, h...)
end

per(d) = mod(d + 0.5, 1.0) - 0.5
prof(x) = begin
    r2 = per(x[1] - 0.3)^2 + per(x[2] - 0.45)^2 + per(x[3] - 0.5)^2
    q2 = per(x[1] - 0.7)^2 + per(x[2] - 0.55)^2 + per(x[3] - 0.5)^2
    ρ = 1.0 + 30.0 * exp(-r2 / (2 * 0.035^2)) + 12.0 * exp(-q2 / (2 * 0.05^2))
    u = 0.6 * exp(-r2 / (2 * 0.08^2)) - 0.6 * exp(-q2 / (2 * 0.1^2))
    (ρ, u, 0.0, 0.0, 1.0 + 40.0 * exp(-r2 / (2 * 0.02^2)))
end

hier = AMRHierarchy(; nbase = (64, 64, 64), B = 16, backend = BE, scheme = :ctu)
init_base_level!(hier); build_level_tables!(hier, 0)
set_ic!(hier, 0, prof)
pol = BlockRefinementPolicy(; dthresh = 2.0, nbuf = 2, every = 2, lmax = LMAX, lfac = 2.0)
for _ in 1:LMAX + 1; regrid!(hier, pol); end
for l in 1:BA.lmax(hier); set_ic!(hier, l, prof); end
println("levels: ", [length(lv.live) for lv in hier.levels])

# particles: a uniform background and a clump co-moving with the first blob
np = 200_000
rng = let s = UInt32(7); () -> (s = s * 0x0019660d + 0x3c6ef35f; Float32(s >> 8) / Float32(2^24)); end
gauss() = Float32(sqrt(-2log(max(rng(), 1f-7))) * cos(2π * rng()))
hx = Float32[]; hy = Float32[]; hz = Float32[]; hv = Float32[]
for p in 1:np
    if p % 2 == 0
        push!(hx, mod(0.3f0 + 0.03f0 * gauss(), 1f0)); push!(hy, mod(0.45f0 + 0.03f0 * gauss(), 1f0))
        push!(hz, mod(0.5f0 + 0.03f0 * gauss(), 1f0)); push!(hv, 0.6f0)
    else
        push!(hx, rng()); push!(hy, rng()); push!(hz, rng()); push!(hv, 0f0)
    end
end
dev(a) = BA.to_device(hier.be, a, Float32)
parts = (px = dev(hx), py = dev(hy), pz = dev(hz), vx = dev(hv), vy = dev(zero(hv)), vz = dev(zero(hv)))
mass = 1.0 / np

mv = ZoomMovie(; temp_fac = 100.0)
w = ZoomMovieWriter(outdir, mv, hier; eps_gas = parse(Float64, get(ENV, "ZM_EPS_GAS", "0.01")),
                    eps_dm = parse(Float64, get(ENV, "ZM_EPS_DM", "0.05")),
                    mstep = parse(Int, get(ENV, "ZM_MSTEP", "4")),
                    burst = parse(Int, get(ENV, "ZM_BURST", "3")),
                    shift = parse(Float64, get(ENV, "ZM_SHIFT", "0")))
BA.ZOOMMOVIE[] = mv
zoommovie_keyframe!(w, hier)
zoommovie_dm!(w, hier, parts; mass_code = mass)
for step in 1:NROOT
    mv.root = step
    dt = advance_hierarchy!(hier)
    particles_drift!(hier, parts, dt)
    zoommovie_dm!(w, hier, parts; mass_code = mass)
    if get(ENV, "ZM_CHECK", "0") == "1" && step % 5 == 0   # error of the stream as it stands (rate-cap lag included)
        flush(w); e = zoommovie_stream_error(outdir, mv)
        println("  step $step: composite error now  D=", round(e.D, sigdigits = 2), "  W=", round(e.W, sigdigits = 2), "  T=", round(e.T, sigdigits = 2),
                "   after 1-px shift: D=", round(e.Dshift, sigdigits = 2), "  T=", round(e.Tshift, sigdigits = 2))
    end
    for l in 0:BA.lmax(hier); update_scales!(hier, l); end
    step % 2 == 0 && (regrid!(hier, pol); zoommovie_regrid!(w, hier))
    step % 10 == 0 && (flush(w); println("step $step  t=$(round(w.t_root, digits=4))  levels ",
                                         [length(lv.live) for lv in hier.levels]))
end
BA.ZOOMMOVIE[] = nothing
zoommovie_keyframe!(w, hier)                       # final state, rate cap lifted
zoommovie_dm!(w, hier, parts; mass_code = mass)
flush(w)
println("records per level: ", w.nwritten, "   left alone: ", w.nskipped)
println("planes per record: ", round.(w.nplanes ./ max.(w.nwritten, 1), digits = 2),
        "   payload MiB per level: ", round.(w.nbytes ./ 2^20, digits = 2),
        "   gas/dm: ", round.(w.kbytes ./ 2^20, digits = 2))
println("stream error, gas: ", zoommovie_stream_error(outdir, mv), "\n              dm:  ",
        zoommovie_stream_error(outdir, mv; dm = true))
close(w)
sz = sum(filesize(joinpath(outdir, f)) for f in readdir(outdir) if f != "index.html")
println("movie in ", outdir, "  (", round(sz / 2^20, digits = 2), " MiB: payload ",
        round(w.cbytes / 2^20, digits = 2), " MiB compressed from ", round(sum(w.nbytes) / 2^20, digits = 2),
        ", index ", round(filesize(joinpath(outdir, "index.bin")) / 2^20, digits = 2), ")")
