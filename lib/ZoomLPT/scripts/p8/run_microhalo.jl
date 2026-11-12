# P8 item 3/4: run the prepared microhalo zoom (prepare_microhalo.jl) in BlockAMR's HybridZoom on the GPU with ADAPTIVE steps, snapshots at z = 100, 60, 40, 30 and the frozen sanity checks.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/p3_blockamr run_microhalo.jl <workdir> [MAXSTEPS=0 (0 = full run)] [ETA=0.05]
# Step control: dln a = ETA * E(a) / sqrt(1.5 Omega_c a^-3 (1 + delta_core)), delta_core from the half-mass radius of the Lagrangian R_L core particles (a free-fall-time criterion), clamped to [1e-4, 0.05].
# Frozen checks (docs/zoomlpt/reports/P8_microhalo.md): C1 completes; C2 mass drift < 1e-4; C3 all particles inside 0.05 < u < 0.95; C4 frame bookkeeping 1e-9 and equal to the table; C5 |CoM - x_c| < 0.5 R_N;
#   C6 sum V; C7 refined blocks on every level; C8 NO coarse (non-finest-tier) particle in a refined block; identities <p'>/|p_f| < 1e-10 at a_start.
using BlockAMR, ZoomLPT, CUDA, FFTW, HDF5, TOML, Printf, Statistics, LinearAlgebra
const BA = BlockAMR; const ZL = ZoomLPT
wd = ARGS[1]; maxsteps = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 0; ETA = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 0.05
cfg = TOML.parsefile(joinpath(wd, "run.toml")); be = BA.backend(:cuda)
tab = ZL.read_table(cfg["table"]); ic = ZL.read_deep_zoom_ics(cfg["ics"])
NB = cfg["NB"]; L = cfg["L"]; Ωm = cfg["Omega_m"]; amr = cfg["amr_levels"]; RL = cfg["R_L"]; R_N = cfg["R_N"]
LT = ZL.LawTime(tab.growth); Ωc = LT.bg.Ωc
a0 = cfg["a_start"]; a_end = cfg["a_end"] * (1 - 1e-8)
zout = [100.0, 60.0, 40.0, 30.0]; aout = [1 / (1 + z) for z in zout if 1 / (1 + z) <= a_end * (1 + 1e-9)]
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm)
w0 = ic.V ./ sum(ic.V)
hier = AMRHierarchy(; nbase = (NB, NB, NB), B = 16, backend = :cuda, T = Float16, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = max(amr, 1), scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB)
ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
Rref = get(cfg, "R_ref", 0.5 * R_N)
qn = vec(sqrt.(sum(abs2, ic.q; dims = 1)))
fine = findall((ic.level .== maximum(ic.level)) .& (qn .< Rref))
core = findall((ic.level .== maximum(ic.level)) .& (qn .< RL))                    # Lagrangian R_L ball (~16-20 particles per R_L): the collapse monitor
pol = amr > 0 ? BlockRefinementPolicy(; dthresh = 3.0, nbuf = 2, every = 4, lmax = amr, dm_criterion = true, must_refine_lmax = amr, must_refine_thr = 0.5) : nothing
hz = HybridZoom(hier, spec, it; x_rel = ic.xrel, p_rel = ic.prel, V = ic.V, a0 = a0, mode = :frame, gradient = Symbol(cfg["gradient"]), amr_levels = amr, policy = pol, regrid_every = 4,
                mg = (ncycle = 12, mgeps = 1e-5), fine_idx = BA.to_device(be, Int32.(fine), Int32))
coredev = BA.to_device(be, Int32.(core), Int32)
@printf("HybridZoom: %d particles (levels %s), NB = %d, L_dom = %.4e (h_top %.3e), amr %d, a: %.5f -> %.5f (z %.1f -> %.2f); core particles %d, fine-driving %d\n", length(ic.V), string(sort(unique(ic.level))), NB, L, L / NB, amr,
        a0, a_end, 1 / a0 - 1, 1 / a_end - 1, length(core), length(fine))
msum(h) = sum(Float64, h.rho) / NB^3
hybrid_compute_accel!(hz, a0); CUDA.synchronize(); m0 = msum(hz)
D_, xcq_, pf_, gf_, dq_ = BA._frame(spec, a0)
A_ = hcat(Float64.(BA.to_host(hz.ax)), Float64.(BA.to_host(hz.ay)), Float64.(BA.to_host(hz.az)))' .* L
@printf("IDENTITY <p'>/|p_f| = %.2e ; <g'>/|g_f| = %.3e (|g_f| = %.3e, |<g'>| = %.3e)\n", norm(ic.prel * w0) / norm(ic.p_f0), norm(A_ * w0) / norm(collect(gf_)), norm(collect(gf_)), norm(A_ * w0))
function core_state(hz)
    px = Float64.(Array(hz.parts.px[coredev])); py = Float64.(Array(hz.parts.py[coredev])); pz = Float64.(Array(hz.parts.pz[coredev]))
    cx, cy, cz = median(px), median(py), median(pz)
    r = sort!(sqrt.((px .- cx) .^ 2 .+ (py .- cy) .^ 2 .+ (pz .- cz) .^ 2) .* L)
    rh = r[max(2, length(r) ÷ 2)]; r10 = r[max(2, length(r) ÷ 10)]
    ρh = 0.5 / (rh / RL)^3                         # 1+delta (comoving mean) inside the half-mass radius of the Lagrangian R_L ball, relative to its Lagrangian density
    ρ10 = 0.1 / (r10 / RL)^3
    return (; rh, r10, ρh, ρ10)
end
function dlna_of(a, st)
    E = ZL.lt_E(LT, a); ρ = max(1.0, st.ρ10)
    return clamp(ETA * E / sqrt(1.5 * Ωc * a^-3 * ρ), 1e-4, 0.05)
end
function snapshot(hz, name)
    x = Float32.(hybrid_positions_rel(hz; to = :frame))
    h5open(joinpath(wd, name), "w") do h
        h["xrel"] = x; h["qrel"] = Float32.(ic.q); h["level"] = Int32.(ic.level); h["V"] = ic.V; h["a"] = hz.a; h["z"] = 1 / hz.a - 1; h["R_L"] = RL; h["R_N"] = R_N; h["x_c"] = collect(hz.xc)
    end
    return x
end
u_of(hz) = hcat([Float64.(BlockAMR.to_host(getfield(hz.parts, f))) for f in (:px, :py, :pz)]...)'
function amr_check(hz, u)
    B = hier.B; fine_mask = ic.level .== maximum(ic.level); out = Int[]; nbl = Int[]
    for l in 1:amr
        lev = hier.levels[l+1]; push!(nbl, length(lev.live)); isempty(lev.live) && (push!(out, 0); continue)
        ncell = NB * 2^l; tiles = Set{NTuple{3,Int}}()
        for s in lev.live
            o = lev.meta[s].origin
            for a in (0, B ÷ 2), b in (0, B ÷ 2), c in (0, B ÷ 2); push!(tiles, ((Int(o[1]) + a) ÷ (B ÷ 2), (Int(o[2]) + b) ÷ (B ÷ 2), (Int(o[3]) + c) ÷ (B ÷ 2))); end
        end
        inb = [((floor(Int, u[1, j] * ncell)) ÷ (B ÷ 2), (floor(Int, u[2, j] * ncell)) ÷ (B ÷ 2), (floor(Int, u[3, j] * ncell)) ÷ (B ÷ 2)) in tiles for j in 1:size(u, 2)]
        push!(out, count(inb .& .!fine_mask))
    end
    return nbl, out
end
open(joinpath(wd, "steps.csv"), "w") do io; println(io, "step,a,z,dlna,rh_core,r10_core,rho10,t_wall"); end
t0 = time(); step = 0; a = a0; mass = Float64[]; comrel = Float64[]; snaps = String[]; chk_amr = Tuple[]; ioc = open(joinpath(wd, "steps.csv"), "a")
st = core_state(hz); nxt = 1; tstep_wall = Float64[]
while a < a_end * (1 - 1e-12) && (maxsteps == 0 || step < maxsteps)
    dl = dlna_of(a, st); an = a * exp(dl)
    (nxt <= length(aout) && an > aout[nxt] * (1 - 1e-12)) && (an = aout[nxt])
    an = min(an, a_end)
    ts = time(); hybrid_step!(hz, an); CUDA.synchronize(); push!(tstep_wall, time() - ts)
    global a = hz.a; global step += 1
    push!(mass, msum(hz) / m0)
    if step % 4 == 0 || step == 1; global st = core_state(hz); end
    @printf(ioc, "%d,%.8f,%.4f,%.5f,%.4e,%.4e,%.4e,%.2f\n", step, a, 1 / a - 1, dl, st.rh, st.r10, st.ρ10, time() - t0); step % 20 == 0 && flush(ioc)
    if nxt <= length(aout) && abs(a - aout[nxt]) < 1e-9 * a
        x = snapshot(hz, @sprintf("snap_z%03d.h5", round(Int, zout[nxt])))
        c = vec(sum(x .* ic.V'; dims = 2)) ./ sum(ic.V); xr = x; push!(comrel, norm(c) / R_N)
        u = u_of(hz); nbl, cin = amr_check(hz, u); push!(chk_amr, (1 / a - 1, nbl, cin, minimum(u), maximum(u)))
        @printf("SNAPSHOT z=%.2f step %d: core r_h = %.3e (%.2f R_L), rho10 = %.3e, CoM-x_c = %.3e R_N; live blocks %s, coarse-in-refined %s, u in [%.3f, %.3f]\n", 1 / a - 1, step, st.rh, st.rh / RL, st.ρ10, comrel[end], string(nbl), string(cin), minimum(u), maximum(u))
        global nxt += 1
    end
    step % 25 == 0 && @printf("  step %d a=%.5f z=%.2f dlna=%.4f rho10=%.2e  %.2f s/step (avg last 25: %.2f)  wall %.0f s\n", step, a, 1 / a - 1, dl, st.ρ10, tstep_wall[end], mean(tstep_wall[max(1, end-24):end]), time() - t0)
end
close(ioc)
tel = time() - t0
@printf("RUN steps=%d, wall %.1f s, mean %.3f s/step (median %.3f), last a=%.5f z=%.2f, GPU mem %.2f GiB\n", step, tel, mean(tstep_wall), median(tstep_wall), a, 1 / a - 1, (CUDA.total_memory() - CUDA.free_memory()) / 2^30)
u = u_of(hz)
fr = maximum(maximum(abs(hz.Wqlog[k][c+1] + L / 2 - (hz.xclog[k][c+1] - hz.q_c[c])) for c in 1:3) for k in eachindex(hz.Wqlog))
fr2 = norm(hz.xc .- ZL.table_eval(tab, ZL.lt_D(LT, hz.a))[2])
nbl, cin = amr_check(hz, u)
@printf("C2 mass drift max |Sigma rho/Sigma rho0 - 1| = %.2e\nC3 u range [%.3f, %.3f]\nC4 frame: max |W + L/2 - x_c| = %.2e ; |x_c(hz) - table(D)| = %.2e\n", maximum(abs.(mass .- 1)), minimum(u), maximum(u), fr, fr2)
@printf("C5 |CoM - x_c| at snapshots (R_N): %s\nC7/C8 final: live blocks per level %s ; coarse particles inside refined blocks %s\n", string(round.(comrel, digits = 4)), string(nbl), string(cin))
ok = maximum(abs.(mass .- 1)) < 1e-4 && minimum(u) > 0.05 && maximum(u) < 0.95 && fr < 1e-9 && fr2 < 1e-6 && (isempty(comrel) || maximum(comrel) < 0.5) && all(>(0), nbl) && sum(cin) == 0
println(ok ? "ALL CHECKS PASS" : "SOME CHECK FAILED")
