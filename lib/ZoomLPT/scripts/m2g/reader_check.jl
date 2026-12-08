# Load-only check of a complete IC set with the gas-run reader code path (run_gas.jl lines ~35-66, 154-170): run.toml -> table + ics.h5 + ics_tiers.h5 (+ tier mask), species.jls (npart, lamr0..lmax levels,
# xrel_new/prel_new), then ZL.Species.sample_levels_lag at sample points inside every static level crop (no simulation).
#   julia -t 8 --project=../p10 reader_check.jl <run.toml> <species.jls>
using ZoomLPT, HDF5, TOML, Serialization, Printf, LinearAlgebra, Statistics
const ZL = ZoomLPT
cfg = TOML.parsefile(ARGS[1]); t0 = time()
tab = ZL.read_table(cfg["table"]); ic = ZL.read_deep_zoom_ics(cfg["ics"])
tier_h5 = h5open(cfg["tiers"], "r") do h; (; tier = Int.(read(h["tier"])), r_out = read(h["r_out"]), d = read(h["d"])); end
MASKM = h5open(h -> haskey(h, "tiermask") ? ZL.read_tier_mask(h) : nothing, cfg["tiers"], "r")
L = cfg["L"]; h_top = cfg["h_top"]; a0 = cfg["a_start"]; RL = cfg["R_L"]
@printf("ics: %d particles, a_start %.6f ; tiers file: %d tier labels, mask %s [%.1f s]\n", size(ic.q, 2), a0, length(tier_h5.tier), MASKM === nothing ? "none" : "yes", time() - t0)
length(tier_h5.tier) == size(ic.q, 2) || error("tiers/ics particle count mismatch")
lstat = maximum(max(0, ceil(Int, log2(h_top / d) - 1e-9)) for d in tier_h5.d)
SPEC = deserialize(ARGS[2])
SPEC.npart == size(ic.q, 2) || error("species file has $(SPEC.npart) particles, the prep $(size(ic.q, 2))")
SPEC.lamr0 + lstat <= SPEC.lmax || error("species file lacks levels: lamr0 $(SPEC.lamr0) + lstat $lstat > lmax $(SPEC.lmax)")
ic2 = merge(ic, (; xrel = SPEC.xrel_new, prel = SPEC.prel_new)); size(ic2.xrel) == size(ic.xrel) || error("xrel_new shape")
@printf("species: lamr0 %d lstat %d lmax %d ; v_bc = (%.4f %.4f %.4f) km/s ; d_b = (%.3e %.3e %.3e) Mpc/h ; xrel_new-xrel rms %.3e ; finite xrel_new %s prel_new %s\n", SPEC.lamr0, lstat, SPEC.lmax, SPEC.vbc..., SPEC.db_shift...,
        sqrt(mean(abs2, SPEC.xrel_new .- ic.xrel)), all(isfinite, SPEC.xrel_new), all(isfinite, SPEC.prel_new))
# sample points: centres of the stored blocks of each level crop (Lagrangian = Eulerian here: the displacement is small), plus the frame centre
ok = true
for lv in 0:lstat
    cr = SPEC.levels[SPEC.lamr0+lv]; sb = cr.sb; B = sb isa ZL.Species.BlockArr ? sb.B : 0
    pts = NTuple{3,Float64}[]
    if B > 0
        for I in findall(b -> b !== nothing, sb.grid)[1:max(1, length(sb.grid) ÷ 200):end]; push!(pts, ntuple(a -> cr.first[a] + (( I[a] - 0.5) * B) * cr.dx, 3)); end
    else
        for t in 1:200; push!(pts, ntuple(a -> cr.first[a] + (0.15 + 0.7 * rand()) * cr.n[a] * cr.dx, 3)); end
    end
    x = ntuple(a -> [p[a] for p in pts], 3)
    D, V1, V2, V3 = ZL.Species.sample_levels_lag(SPEC.levels, SPEC.lamr0, lv, x; q0 = Tuple(Float64.(SPEC.db_shift)))
    nf = count(isfinite, D); rD = sqrt(mean(abs2, filter(isfinite, D))); rV = sqrt(mean(abs2, filter(isfinite, V1)))
    @printf("  level %2d (L%d): crop %s %s, %d sample points, finite %d, rms delta_b %.3e, rms vb_x %.3e km/s\n", lv, SPEC.lamr0 + lv, string(cr.n), B > 0 ? "block-sparse B=$B" : "dense", length(pts), nf, rD, rV)
    nf > 0 || (global ok = false)
end
println(ok ? "READER CHECK PASSED [$(round(time() - t0, digits=1)) s]" : "READER CHECK FAILED")
