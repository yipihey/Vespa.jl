# T2a / WP-G: consistency checks of the stored oracle data against the independent parent snapshots (Float32).
# usage: julia -t 16 --project=<env> verify_oracle.jl [target=halo01] [B=10]
using ZoomLPT, DiscoDJNative, HDF5, Printf, Random, LinearAlgebra
include(joinpath(@__DIR__, "common.jl")); include(joinpath(@__DIR__, "lib.jl")); include(joinpath(@__DIR__, "metrics.jl"))
name = length(ARGS) >= 1 ? ARGS[1] : "halo01"; B = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 10.0
h = h5open(joinpath(WG, "oracle", @sprintf("%s_B%02d.h5", name, B)), "r")
al = read(h["a"]); nst = length(al)
println("file: ", name, " B=", B, " steps stored: ", nst, "  R_N=", read_attribute(h, "R_N"), " R_S=", read_attribute(h, "R_S"))
Sidx = Int.(read(h["S_idx"])); Nidx = Int.(read(h["N_idx"])); xc = read(h["xc"]); ncom = read(h["N_com"])
for (jo, z) in enumerate(OUT_Z)
    k = step_of_z(al, z)
    snap = h5open(f -> (read(f["pos"]), read(f["mom"])), joinpath(WG, "parent", @sprintf("snap_z%.1f.h5", z)), "r")
    Sp = h5read(joinpath(WG, "oracle", @sprintf("%s_B%02d.h5", name, B)), "S_pos", (:, :, k))
    dS = maximum(abs(minimg(Float64(snap[1][c, Sidx[e]]) - Sp[c, e], L_BOX)) for c in 1:3, e in eachindex(Sidx)) / H_MESH
    Np_ = read(h["N_pos_out"])[:, :, jo]; Mp = read(h["N_mom_out"])[:, :, jo]
    dN = maximum(abs(minimg(Float64(snap[1][c, Nidx[e]]) - Np_[c, e], L_BOX)) for c in 1:3, e in eachindex(Nidx)) / H_MESH
    dM = maximum(abs.(Float64.(snap[2][:, Nidx]) .- Mp)) / maximum(abs.(Mp))
    dcom = norm(ncom[:, k] .- vec(sum(Np_; dims = 2)) ./ size(Np_, 2)) / H_MESH
    @printf "z=%.1f step %3d: max|S_pos - snapshot| = %.2e h (F32 quantisation ~1e-5), N_pos %.2e h, N_mom rel %.2e, COM mismatch %.2e h, |xc - COM_N| = %.3f h\n" z k dS dN dM dcom norm(xc[:, k] .- ncom[:, k]) / H_MESH
end
drift = [norm(xc[:, k] .- ncom[:, k]) / H_MESH for k in 1:nst]
@printf "frame centre x_c(D) (filtered 3LPT) vs parent zone-N COM: |dx| / h_mesh at z=49: %.3f, max over steps %.3f, at z=0 %.3f\n" drift[1] maximum(drift) drift[end]
# independent recomputation of the a_lm at z = 0 from the Float32 snapshot
f = load_field(); shf = ZL.lpt_shapes(f; order = 3, k_c = KC, n = NFILT)
q_c = read(h["q_c"]); RN = read_attribute(h, "R_N")
S = ZL.ZoomSetup(f; q_c, R_N = RN, w = 0.64 * RN, t = 4 * H_MESH, order = 3, k_c = KC, n = NFILT, l_max = LMAX, shapes = shf)
snap = h5open(f -> Float64.(read(f["pos"])), joinpath(WG, "parent", "snap_z0.0.h5"), "r")
D = read(h["D"])[end]
xcS = ZL.frame_center(S, D)[1]
Xrel = Matrix{Float64}(undef, 3, length(S.zs.idxF))
for (e, jj) in enumerate(S.zs.idxF), c in 1:3; Xrel[c, e] = minimg(snap[c, jj] - xcS[c], L_BOX); end
hm = L_BOX / (S.mesh_factor * S.Np); rmin = S.R_out - S.t_out / 2
for e in S.rem_idx; rmin = min(rmin, norm(Xrel[:, e])); end
Rz = rmin - sqrt(3.0) * (S.assign_order / 2) * hm; Rp = min(0.5 * (S.zs.R_S + Rz), Rz - 0.25 * (Rz - S.zs.R_N))
S2 = (; zs = S.zs, L = S.L, Np = S.Np, l_max = S.l_max, R_out = S.R_out, t_out = S.t_out, R_proj = Rp, mesh_factor = S.mesh_factor, deconv = S.deconv,
      assign_order = S.assign_order, image_correction = S.image_correction, image_mesh = S.image_mesh, inner_idx = S.inner_idx, inner_w = S.inner_w, rem_idx = S.rem_idx, rem_w = S.rem_w)
alm2, = ZL.far_field_core(S2, Xrel, xcS)
alm = read(h["alm"])[:, end]
nl(a, l) = norm(a[l^2+1:(l+1)^2])
@printf "z=0 a_lm recomputed from the F32 snapshot vs stored: |dxc| = %.2e Mpc/h, R_proj %.3f vs %.3f\n" norm(xcS .- xc[:, end]) Rp read(h["R_proj"])[end]
for l in (0, 1, 2, 3, 6, 12, 24)
    @printf "  l=%2d |stored| = %.4e   |diff| = %.3e\n" l nl(alm, l) norm(alm[l^2+1:(l+1)^2] .- alm2[l^2+1:(l+1)^2])
end
# LPT-table far field (D = 1) vs the oracle far field at z = 0, i.e. the quantity the zoom run will see
alm3, = ZL.far_field(S, D)
@printf "LPT (unfiltered->filtered 3LPT, k_c = %.3f) a_lm at D=1 vs oracle: " KC
println(join([@sprintf("l=%d: %.3e/%.3e", l, norm(alm3[l^2+1:(l+1)^2] .- alm[l^2+1:(l+1)^2]), nl(alm, l)) for l in (1, 2, 3, 6)], "  "))
