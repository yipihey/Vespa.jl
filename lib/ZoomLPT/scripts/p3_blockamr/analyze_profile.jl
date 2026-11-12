# Halo01 z=0 density profile: parent PM (256^3, same mesh) vs hybrid (no AMR) vs hybrid with AMR.
using HDF5, Printf, Statistics
const P3 = "/zpool/nvme/data/tabel_scratch/deepzoom/p3"; const L = 500.0; const h = L / 256
mg(d) = d - L * round(d / L)
c0 = h5open("/zpool/nvme/data/tabel_scratch/zoomlpt/wpG/targets.h5") do f; read(f["halo01"]["centre_z0.0"]); end
par = h5open("/zpool/nvme/data/tabel_scratch/zoomlpt/wpG/parent/snap_z0.0.h5") do f; read(f["pos"]); end   # n×3
edges = exp.(range(log(0.5), log(14.0); length = 13))
function prof(X, V, c)   # X 3×n
    r = [sqrt(sum(k -> mg(X[k, j] - c[k])^2, 1:3)) for j in axes(X, 2)]
    m = zeros(12); cnt = zeros(Int, 12)
    for j in eachindex(r); b = searchsortedlast(edges, r[j]); (1 <= b <= 12) && (m[b] += V[j]; cnt[b] += 1); end
    ρ = [m[b] / (4π / 3 * (edges[b+1]^3 - edges[b]^3)) for b in 1:12]
    return ρ, cnt
end
sel = findall(j -> abs(mg(par[1, j] - c0[1])) < 20 && abs(mg(par[2, j] - c0[2])) < 20 && abs(mg(par[3, j] - c0[3])) < 20, 1:size(par, 2))
Xp = Float64.(par[:, sel]); ρp, np = prof(Xp, fill(h^3, length(sel)), c0)
noamr = h5open(joinpath(P3, "parity_halo01_RT200_frame_native_N144.h5")) do f; read(f["pos"])[:, :, 3]; end
amr = h5open(joinpath(P3, get(ENV, "P3_AMR", "amr_halo01_frame_L3_ldm2_dth3.0.h5"))) do f; (; pos = read(f["pos"])[:, :, 3], V = read(f["V"]), nblk = read(f["nblk"])); end
ref = h5open(joinpath(P3, "ref_halo01_RT200_noimg.h5")) do f; read(f["pos_out"])[:, :, 3]; end
ρn, nn = prof(noamr, amr.V, c0); ρa, na = prof(amr.pos, amr.V, c0); ρr, nr = prof(ref, amr.V, c0)
io = IOBuffer()
println(io, "halo01 z=0 mass-density profile rho/rho_mean about the parent centre (R200c=1.54, R200m=3.18 h^-1Mpc; mesh h=1.95)")
println(io, "  r_lo   r_hi |  parent(n)   | reference-PM hybrid | BlockAMR hybrid, no AMR | BlockAMR hybrid + AMR(L3) | ratio AMR/parent | ratio AMR/noAMR")
for b in 1:12
    @printf(io, " %5.2f %5.2f | %9.2f (%5d) | %9.2f | %9.2f | %9.2f | %6.3f | %6.3f\n", edges[b], edges[b+1], ρp[b], np[b], ρr[b], ρn[b], ρa[b], ρa[b] / ρp[b], ρa[b] / ρn[b])
end
d = (amr.pos .- noamr) ./ h; r = sqrt.(sum(abs2, d; dims = 1))[:]
@printf(io, "AMR vs no-AMR hybrid positions z=0: rms %.3f max %.3f median %.3f cells; final blocks/level %s\n", sqrt(mean(abs2, r)), maximum(r), median(r), string(amr.nblk[:, end]))
txt = String(take!(io)); println(txt); write(joinpath(P3, "profile_halo01.txt"), txt)
