# P13a (c): predicted infall region vs the Lagrangian region of the FoF members (z=20).  julia --project=../p10 -t16 infall.jl [group=z20_bs0.84] [rfac=3.0] [order=2]
include("common.jl")
using CUDA, LinearAlgebra
grp = length(ARGS) >= 1 ? ARGS[1] : "z20_bs0.84"; rfac = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 3.0; order = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 2
g = PP.GrowthTable(OMEGA_M)
eng = StreamFFT.Engine(Float32; budget = 30 * 2^30, host_budget = 400 * 2^30, path = :A)
wrap(d, L) = d - L * round(d / L)
lq(e, N, L) = ((((e - 1) % N) + 0.5) * L / N, (((((e - 1) ÷ N) % N)) + 0.5) * L / N, ((((e - 1) ÷ N^2)) + 0.5) * L / N)
targets = Tuple[]
# T005 (P10 rank 5) ; T4 A1 A2 B1 B2
let f = h5open("/zpool/nvme/data/tabel_scratch/deepzoom/p10/halos_z20.h5", "r")
    push!(targets, ("T005", "p10", Int.(read(f["ids/005"])), zeros(3)))
    close(f)
end
h5open("/zpool/nvme/data/tabel_scratch/zoomlpt/wpL/targets.h5", "r") do f
    for t in ("A1", "A2", "B1", "B2"); push!(targets, (t, "t4", Int.(read(f[t]["ids"])), vec(read(f[t]["q_c"])))); end
end
q_c_p10 = h5open(f -> read(f["q_c"]), "/zpool/nvme/data/tabel_scratch/deepzoom/p10/halos_z20.h5", "r"); size(q_c_p10, 1) == 3 || (q_c_p10 = permutedims(q_c_p10))
targets[1] = ("T005", "p10", targets[1][3], q_c_p10[:, 5])
cache = Dict{String,Any}()
for (name, parname, ids, qfof) in targets
    par = PARENTS[parname]; N = par.N; L = par.L
    δ = get!(cache, parname) do; h5open(f -> Float32.(read(f["delta"])), par.delta, "r"); end
    p = load_patches(joinpath(OUT, "patches_$(parname).h5"), grp)
    d = [sqrt(sum(k -> wrap(qfof[k] - p.q[k, j], L)^2, 1:3)) for j in eachindex(p.R)]
    j = argmin(d)
    @printf("\n=== %s (%s): FoF Np=%d, nearest patch d=%.4f = %.2f R_p, R_p=%.4f (%.1f cells), M_patch/M_FoF=%.2f, z_c=%.1f ===\n", name, parname, length(ids), d[j], d[j] / p.R[j], p.R[j], p.R[j] / (L / N), p.M[j] / (length(ids) * mpart(par)), p.zc[j])
    qc = p.q[:, j]; Rp = p.R[j]
    coarsen = parname == "p10" ? 512 : 0
    t = @elapsed pr = PP.predict_infall(δ, L, qc, Rp, 20.0; growth = g, order, region_factor = rfac, coarsen, engine = eng)
    n = pr.n; hc = pr.hcell
    cellof(q) = ntuple(k -> mod(floor(Int, mod(q[k], L) / hc), n) + 1, 3)
    nA = Dict{NTuple{3,Int},Int}(); qa = zeros(3, length(ids))
    for (m, e) in enumerate(ids)
        q = lq(e, N, L); c = cellof(q); nA[c] = get(nA, c, 0) + 1
        for k in 1:3; qa[k, m] = wrap(q[k] - qc[k], L); end
    end
    sel = Set(Tuple(ci) for ci in pr.idx)
    inside = sum(get(nA, c, 0) for c in sel; init = 0)
    recall = inside / length(ids)
    Vpred = pr.nsel * hc^3; Vact = length(ids) * (L / N)^3
    ra = sqrt.(vec(sum(abs2, qa; dims = 1))); rp = sqrt.(vec(sum(abs2, pr.qrel; dims = 1)))
    cellsA = length(nA); jac = length(intersect(Set(keys(nA)), sel)) / length(union(Set(keys(nA)), sel))
    @printf("  predict_infall %.1f s (order %d, coarse n=%d, r_sel=%.4f = %.2f R_p)\n", t, order, n, pr.rsel, pr.rsel / Rp)
    @printf("  recall %.3f   V_pred/V_actual %.2f   Jaccard(cells) %.3f   |q| pct 50/90/99 [R_p]: actual %.2f %.2f %.2f   predicted %.2f %.2f %.2f\n", recall, Vpred / Vact, jac,
            [quantile(ra, x) / Rp for x in (0.5, 0.9, 0.99)]..., [quantile(rp, x) / Rp for x in (0.5, 0.9, 0.99)]...)
    cov(qm) = (c = qm .- mean(qm; dims = 2); eigen(Symmetric(c * c' / size(qm, 2))).values)
    ea = sqrt.(5 .* cov(qa)) ./ Rp; ep = sqrt.(5 .* cov(pr.qrel)) ./ Rp
    @printf("  ellipsoid semi-axes [R_p] (sqrt(5 eig cov)): actual %.2f %.2f %.2f   predicted %.2f %.2f %.2f\n", reverse(ea)..., reverse(ep)...)
end
