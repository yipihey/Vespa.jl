# ic-l29: compare two IC sets of the same layout (cube vs anisotropic patch): identical particle set/order; displacement / momentum differences per tier and inside the mask.
#   julia --project=../p10 cmp_ics_aniso.jl <run A toml> <run B toml> [mask cells.h5]   (A = reference cube)
using ZoomLPT, TOML, HDF5, Printf, Statistics; const ZL = ZoomLPT
cA = TOML.parsefile(ARGS[1]); cB = TOML.parsefile(ARGS[2]); A = ZL.read_deep_zoom_ics(cA["ics"]); B = ZL.read_deep_zoom_ics(cB["ics"])
println("particles ", size(A.xrel, 2), " vs ", size(B.xrel, 2), " ; q identical: ", A.q == B.q, " ; V identical: ", A.V == B.V, " ; level identical: ", A.level == B.level)
tier = h5open(h -> Int.(read(h["tier"])), cA["tiers"])
dxr = sqrt(mean(abs2, A.xrel .- A.q)); prr = sqrt(mean(abs2, A.prel))
dX = vec(sqrt.(sum(abs2, A.xrel .- B.xrel; dims=1))) ./ dxr; dP = vec(sqrt.(sum(abs2, A.prel .- B.prel; dims=1))) ./ prr
@printf("rms displacement %.3e, rms prel %.3e ; frame x_c0 diff %.3e, p_f0 diff %.3e\n", dxr, prr, maximum(abs.(A.x_c0 .- B.x_c0)), maximum(abs.(A.p_f0 .- B.p_f0)))
@printf("%-6s %-10s %-12s %-12s %-12s %-12s\n", "tier", "count", "dx max", "dx rms", "dp max", "dp rms (relative to the rms displacement / momentum)")
for t in sort(unique(tier)); m = tier .== t; @printf("%-6d %-10d %-12.3e %-12.3e %-12.3e %-12.3e\n", t, count(m), maximum(dX[m]), sqrt(mean(abs2, dX[m])), maximum(dP[m]), sqrt(mean(abs2, dP[m]))); end
if length(ARGS) >= 3
    cells = h5open(h -> Int.(read(h["cells"])), ARGS[3]); dm = 16384.0 / 2.0^24; lo = vec(minimum(cells; dims=2)); hi = vec(maximum(cells; dims=2))
    P = A.q .+ A.q_c; inb = [all(lo[a] - 1 <= floor(Int, P[a, e] / dm) <= hi[a] + 1 for a in 1:3) for e in 1:size(P, 2)]
    @printf("inside the mask bounding box (%d particles): dx max %.3e rms %.3e ; dp max %.3e rms %.3e\n", count(inb), maximum(dX[inb]), sqrt(mean(abs2, dX[inb])), maximum(dP[inb]), sqrt(mean(abs2, dP[inb])))
end
