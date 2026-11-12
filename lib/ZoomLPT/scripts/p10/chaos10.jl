# P10: parent chaos floor for the target: parent vs chaos parent (initial displacement + U(-1,1)*1e-6 cell), same fine-tier ID set and metrics as analyze10.
using HDF5, Printf, Statistics, Mmap
include(joinpath(@__DIR__, "common_h10.jl")); include(joinpath(@__DIR__, "..", "t4", "metrics.jl"))
tg = h5open(joinpath(WL, "targets.h5"), "r"); qc = read(tg[TARGET]["q_c"]); idsT = Int.(read(tg[TARGET]["ids"])); MT = read_attribute(tg[TARGET], "M_Msun") * HLITTLE
R200 = (3 * MT / (4π * 200 * RHO_CRIT * OMEGA_M))^(1 / 3)
maskT = falses(NP^3); maskT[idsT] .= true
sfin(e) = s_of((((e - 1) % NP + 0.5) * H_MESH, ((((e - 1) ÷ NP) % NP) + 0.5) * H_MESH, (((e - 1) ÷ NP^2) + 0.5) * H_MESH), qc)
# fine-tier ids: lattice cells within R_f
m = ceil(Int, RF / H_MESH) + 2; c0 = ntuple(c -> floor(Int, qc[c] / H_MESH), 3); ids = Int[]
for dk in -m:m, dj in -m:m, di in -m:m
    sfun_of(qc)(c0[1] + di, c0[2] + dj, c0[3] + dk) < RF && push!(ids, lattice_e(c0[1] + di, c0[2] + dj, c0[3] + dk))
end
mask = maskT[ids]
for z in OUT_Z
    A = Mmap.mmap(joinpath(WL, "parent", @sprintf("snap_z%.1f.pos.f32", z)), Matrix{Float32}, (3, NP^3))
    B = Mmap.mmap(joinpath(WL, "chaos", @sprintf("snap_z%.1f.pos.f32", z)), Matrix{Float32}, (3, NP^3))
    XA = Float64.(A[:, ids]); XB = Float64.(B[:, ids])
    r = target_metrics(; run = (XN = XB, X6 = XB), ref = (XN = XA, X6 = XA), ids_mask = mask, L = L_BOX, h = H_MESH, R_N = RF, R200 = R200)
    @printf "CHAOS z=%.0f: C1 %.5f C2 %.5f C4 %.5f C5 %.5f C6 %.5f (M %d vs %d)\n" z r.C1 r.C2 r.C4 r.C5 r.C6 r.M_run r.M_ref
end
