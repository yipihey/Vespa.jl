# ic-l29: compare two IC sets of the same layout (cube vs anisotropic patch): identical particle set/order; displacement / momentum differences per tier and inside the mask.
#   julia --project=../p10 cmp_ics_aniso.jl <run A toml> <run B toml> [mask cells.h5]   (A = reference cube)
using ZoomLPT, TOML, HDF5, Printf, Statistics, LinearAlgebra; const ZL = ZoomLPT
cA = TOML.parsefile(ARGS[1]); cB = TOML.parsefile(ARGS[2]); A = ZL.read_deep_zoom_ics(cA["ics"]); B = ZL.read_deep_zoom_ics(cB["ics"])
println("particles ", size(A.xrel, 2), " vs ", size(B.xrel, 2), " ; q_c identical: ", A.q_c == B.q_c)
# match by identity (level, lattice position): the coarse tier boundaries depend on the MUSIC padding, which the anisotropic layout changes
key(ic, e) = (Int(ic.level[e]), round(Int, (ic.q[1, e] + ic.q_c[1]) / 1e-8), round(Int, (ic.q[2, e] + ic.q_c[2]) / 1e-8), round(Int, (ic.q[3, e] + ic.q_c[3]) / 1e-8))      # absolute Lagrangian position
ib = Dict(key(B, e) => e for e in 1:size(B.q, 2)); ia = Int[]; jb = Int[]
for e in 1:size(A.q, 2); j = get(ib, key(A, e), 0); j > 0 && (push!(ia, e); push!(jb, j)); end
@printf("matched %d particles (%.4f %% of A, %.4f %% of B); unmatched A %d, B %d\n", length(ia), 100length(ia) / size(A.q, 2), 100length(ia) / size(B.q, 2), size(A.q, 2) - length(ia), size(B.q, 2) - length(ia))
tierA = h5open(h -> Int.(read(h["tier"])), cA["tiers"])
dxr = sqrt(mean(abs2, A.xrel .- A.q)); prr = sqrt(mean(abs2, A.prel))
# ABSOLUTE positions / momenta (the two runs have different frame centres): x = x_c0 + xrel, p = p_f0 + prel
XA = A.xrel[:, ia] .+ A.x_c0; XB = B.xrel[:, jb] .+ B.x_c0; PA = A.prel[:, ia] .+ A.p_f0; PB = B.prel[:, jb] .+ B.p_f0
dX = vec(sqrt.(sum(abs2, XA .- XB; dims=1))) ./ dxr; dP = vec(sqrt.(sum(abs2, PA .- PB; dims=1))) ./ prr; tier = tierA[ia]
@printf("rms displacement %.3e, rms prel %.3e ; frame x_c0 diff %.3e, p_f0 diff %.3e\n", dxr, prr, maximum(abs.(A.x_c0 .- B.x_c0)), maximum(abs.(A.p_f0 .- B.p_f0)))
mX = vec(mean(XA .- XB; dims=2)); mP = vec(mean(PA .- PB; dims=2))
@printf("uniform part of the difference: <dx> = (%.3e, %.3e, %.3e) = %.3e of the rms displacement, <dp> = %.3e of rms p; the table frame is the same physics, a uniform shift is a gauge/frame (bulk psi at the reference cell)\n", mX..., norm(mX) / dxr, norm(mP) / prr)
dX = vec(sqrt.(sum(abs2, (XA .- mX) .- XB; dims=1))) ./ dxr; dP = vec(sqrt.(sum(abs2, (PA .- mP) .- PB; dims=1))) ./ prr      # after removing the uniform part
@printf("%-6s %-10s %-12s %-12s %-12s %-12s\n", "tier", "count", "dx max", "dx rms", "dp max", "dp rms (relative to the rms displacement / momentum)")
for t in sort(unique(tier)); m = tier .== t; @printf("%-6d %-10d %-12.3e %-12.3e %-12.3e %-12.3e\n", t, count(m), maximum(dX[m]), sqrt(mean(abs2, dX[m])), maximum(dP[m]), sqrt(mean(abs2, dP[m]))); end
if length(ARGS) >= 3
    cells = h5open(h -> Int.(read(h["cells"])), ARGS[3]); dm = 16384.0 / 2.0^24; lo = vec(minimum(cells; dims=2)); hi = vec(maximum(cells; dims=2))
    P = A.q[:, ia] .+ A.q_c; inb = [all(lo[a] - 1 <= floor(Int, P[a, e] / dm) <= hi[a] + 1 for a in 1:3) for e in 1:size(P, 2)]
    @printf("inside the mask bounding box (%d particles): dx max %.3e rms %.3e ; dp max %.3e rms %.3e\n", count(inb), maximum(dX[inb]), sqrt(mean(abs2, dX[inb])), maximum(dP[inb]), sqrt(mean(abs2, dP[inb])))
end
