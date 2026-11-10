# WP-F analysis: FoF halos at z = 40,30,25,20, Lagrangian properties of targets, linear environment.
#   julia -t 64 --project=. analyze.jl <runname> <icname>
using ZoomLPT, HDF5, FFTW, Statistics, Printf, LinearAlgebra, DelimitedFiles
include(joinpath(@__DIR__, "fof.jl")); include(joinpath(@__DIR__, "env.jl")); include(joinpath(@__DIR__, "env2.jl"))
const SCRATCH = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpF"
runname, icname = ARGS[1], ARGS[2]
const L = 2.0
const OUT = joinpath(SCRATCH, runname, "analysis"); mkpath(OUT)
const hlittle = 0.67742
const Om_dj = 0.259622 + 0.0488911
const rhocrit = 2.77536627e11            # h^2 Msun / Mpc^3
DM = Dict(200 => 0.0065531, 40 => 0.031282, 30 => 0.0413029, 25 => 0.0492037, 20 => 0.0608662)   # MUSIC D+(z)/D+(0) (radiation-aware), from dz_* runs
D30 = DM[30]
m = read_music_generic(joinpath(SCRATCH, icname, "ic.hdf5"); boxlength=L, fields=[:delta])
rho = music_level(m, m.levelmin).fields[:delta]; N = size(rho, 1)
mp = Om_dj * rhocrit * (L / N)^3          # h^-1 Msun per particle
Vp = (L / N)^3
println("N=$N  particle mass $(mp) h^-1 Msun = $(mp / hlittle) Msun"); flush(stdout)
delta1 = Float64.(rho) ./ D30             # linear delta at D=1 (MUSIC convention, z=0 extrapolated)
println("rms delta(D=1) on grid: ", sqrt(mean(abs2, delta1)), "  rms at z=30: ", sqrt(mean(abs2, delta1)) * D30)
F = rfft(delta1)
qlat(i) = (i - 1) * (L / N)
minimg(d) = d - L * round(d / L)

targets = NamedTuple[]
catalog_summary = Dict{Int,Any}()
for z in (40, 30, 25, 20)
    Psi = h5read(joinpath(SCRATCH, runname, @sprintf("snap_z%02d.h5", z)), "Psi")
    t = @elapsed halos, X, npairs = fof_halos(Psi, L; b=0.2, minnp=32)
    Psi = nothing
    nps = length.(halos); Ms = nps .* mp ./ hlittle      # Msun
    @printf "z=%d: FoF %.0f s, %d pairs, %d halos >=32 particles; Np max %d (M=%.3g Msun); n>=100: %d, n>=1000: %d\n" z t npairs length(halos) (isempty(nps) ? 0 : nps[1]) (isempty(Ms) ? 0.0 : Ms[1]) count(>=(100), nps) count(>=(1000), nps)
    flush(stdout)
    catalog_summary[z] = (nhalo=length(halos), nps=nps)
    # comoving halo centre (periodic COM) + write catalog
    com = zeros(3, length(halos))
    for (ih, h) in enumerate(halos)
        ref = X[:, Int(h[1])]
        for d in 1:3; com[d, ih] = mod(ref[d] + mean(minimg(X[d, Int(p)] - ref[d]) for p in h), L); end
    end
    h5open(joinpath(OUT, @sprintf("halos_z%02d.h5", z)), "w") do f
        f["Np"] = nps; f["com"] = com; f["M_Msun"] = Ms
    end
    z in (30, 20) || continue
    # target selection: 20 most massive + up to 12 spread over 2.4e5 - 1e6 Msun (>=32 particles)
    sel = collect(1:min(20, length(halos)))
    low = [i for i in 1:length(halos) if Ms[i] <= 1e6 && i ∉ sel]
    if !isempty(low)
        pick = unique(round.(Int, range(1, length(low), length=min(12, length(low)))))
        append!(sel, low[pick])
    end
    for (rank, ih) in enumerate(sel)
        h = halos[ih]; np = length(h)
        ijk = [(mod(Int(p) - 1, N) + 1, mod((Int(p) - 1) ÷ N, N) + 1, (Int(p) - 1) ÷ N^2 + 1) for p in h]
        q = [(qlat(a[1]), qlat(a[2]), qlat(a[3])) for a in ijk]
        qr = q[1]
        qc = ntuple(d -> mod(qr[d] + mean(minimg(qq[d] - qr[d]) for qq in q), L), 3)
        rr = [sqrt(sum(minimg(qq[d] - qc[d])^2 for d in 1:3)) for qq in q]
        RL = (3 * np * Vp / (4π))^(1 / 3)
        r90 = quantile(rr, 0.9); rmax = maximum(rr)
        push!(targets, (z=z, rank=ih, sel_rank=rank, Np=np, M_Msun=np * mp / hlittle, qc=qc, RL=RL, r90=r90, rmax=rmax,
                        x=ntuple(d -> com[d, ih], 3)))
    end
end
println("targets: ", length(targets)); flush(stdout)

# linear environment at all targets
radii = exp.(range(log(0.006), log(0.99), length=32))      # h^-1 Mpc; < L/2
qs = hcat([collect(t.qc) for t in targets]...)
tt = @elapsed S, Tt = points_filtered2(F, N, L, qs, radii)
println("environment evaluated in $(round(tt, digits=1)) s"); flush(stdout)
h5open(joinpath(OUT, "env.h5"), "w") do f
    f["radii"] = radii; f["S_D1"] = S; f["T_D1"] = Tt; f["qc"] = qs
    f["z"] = [t.z for t in targets]; f["Np"] = [t.Np for t in targets]; f["M_Msun"] = [t.M_Msun for t in targets]
    f["RL"] = [t.RL for t in targets]; f["r90"] = [t.r90 for t in targets]; f["rmax"] = [t.rmax for t in targets]
    f["rank"] = [t.rank for t in targets]
    f["x"] = hcat([collect(t.x) for t in targets]...)
    f["mp_hMsun"] = mp
end
println("done")
