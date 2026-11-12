# P3 (b): BlockAMR hybrid zoom (no AMR refinement) vs the ZoomLPT reference PM, halo01, R_T = 2 R_N.
#   P3_MODE=frame|cells   P3_GRAD=native|fd4   P3_NB=144   P3_REF=noimg|img
using BlockAMR, ZoomLPT, CUDA, FFTW, HDF5, Printf, Statistics
include(joinpath(@__DIR__, "..", "t6", "common_n.jl"))
include(joinpath(@__DIR__, "hybrid_ics.jl"))
const BA = BlockAMR; const ZL = ZoomLPT
const P3 = "/zpool/nvme/data/tabel_scratch/deepzoom/p3"
mode = Symbol(get(ENV, "P3_MODE", "cells")); grad = Symbol(get(ENV, "P3_GRAD", "fd4")); NB = parse(Int, get(ENV, "P3_NB", "144"))
name = get(ENV, "P3_TARGET", "halo01"); fac = parse(Float64, get(ENV, "P3_FAC", "2.0")); refk = get(ENV, "P3_REF", "noimg")
tag = "$(name)_$(rtname(fac))_$(mode)_$(grad)_N$(NB)"
be = BA.backend(:cuda)
tab = ZL.read_table(joinpath(TDIR, @sprintf("%s_%s.h5", name, rtname(fac))))
ic = read_hybrid_ics(joinpath(ICDIR, @sprintf("hyb_%s_%s.h5", name, rtname(fac))))
al = step_list(); nst = length(al)
L = NB * H_MESH
t0 = time()
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm = OMEGA_M)
hier = AMRHierarchy(; nbase = (NB, NB, NB), B = 16, backend = :cuda, T = Float16, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = 1, scheme = :ctu)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB)
@printf("setup %.1f s (kernel+tables); %d particles, N=%d, L=%.2f\n", time() - t0, size(ic.x, 2), NB, L)
phase = parse.(Float64, split(get(ENV, "P3_PHASE", "0,0,0"), ","))
if mode === :cells; global tag = tag * "_ph" * replace(get(ENV, "P3_PHASE", "0,0,0"), "," => "_"); end
hz = HybridZoom(hier, spec, it; x = ic.x, p = ic.p, V = ic.V, a0 = al[1], mode, gradient = grad, phase)
ref = h5open(joinpath(P3, @sprintf("ref_%s_%s_%s.h5", name, rtname(fac), refk)), "r") do h; (; pos = read(h["pos_out"]), xc = read(h["xc"])); end
outk = Dict{Int,Int}(); for (j, z) in enumerate(OUT_Z); outk[argmin(abs.(al .- 1 / (1 + z)))] = j; end
pos = zeros(3, size(ic.x, 2), 3); wall = Float64[]
hybrid_compute_accel!(hz, al[1]); CUDA.synchronize()
ts = time()
hybrid_run!(hz, al[2:end]; callback = (z, i) -> begin
    haskey(outk, i + 1) && (pos[:, :, outk[i+1]] = hybrid_positions(z))
    i % 50 == 0 && @printf("  step %d/%d  %.1f s\n", i, nst - 1, time() - ts)
end)
trun = time() - ts
fine = ic.level .== 8
res = String[]
for (j, zz) in enumerate(OUT_Z)
    d = pos[:, :, j] .- ref.pos[:, :, j]; dc = d ./ H_MESH; r = sqrt.(sum(abs2, dc; dims = 1))[:]
    w = ic.V ./ sum(ic.V); com = vec(sum(dc .* reshape(w, 1, :); dims = 2)); dr = dc .- com; rr = sqrt.(sum(abs2, dr; dims = 1))[:]
    line = @sprintf("%s z=%.1f: all n=%d max %.4f rms %.4f | COM shift %.4f (%.4f,%.4f,%.4f) | after COM removal max %.4f rms %.4f | level-8 max %.4f rms %.4f | median %.4f  [cells]",
                    tag, zz, length(r), maximum(r), sqrt(mean(abs2, r)), sqrt(sum(abs2, com)), com..., maximum(rr), sqrt(mean(abs2, rr)),
                    maximum(r[fine]), sqrt(mean(abs2, r[fine])), median(r))
    println(line); push!(res, line)
end
@printf("run %.1f s (%.3f s/step), GPU mem %.2f GiB\n", trun, trun / (nst - 1), (CUDA.total_memory() - CUDA.free_memory()) / 2^30)
h5open(joinpath(P3, "parity_$tag.h5"), "w") do h
    h["pos"] = pos; h["ref"] = ref.pos; h["W"] = hcat([collect(w[2:4]) for w in hz.Wlog]...); h["a_log"] = [w[1] for w in hz.Wlog]
    h["xc_log"] = hcat([collect(w[2:4]) for w in hz.xclog]...)
end
write(joinpath(P3, "parity_$tag.txt"), join(res, "\n") * "\n")
