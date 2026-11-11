# T3 conv-MUSIC step 1: one MUSIC2 nested zoom per halo (levelmin 6, levelmax 8, z_start 49, 2LPT, PANPHASIA descriptor of the T2a parent, CLASS
# transfer, Planck 2018 / sigma_8 0.8102 as music_t2a.jl), region = minimum bounding ELLIPSOID of the zone-N (B = 15) Lagrangian lattice points, format = arepo.
# usage: julia -t 4 --project=/zpool/nvme/data/tabel_scratch/zoomlpt/wpJ/env_music lib/ZoomLPT/scripts/t3/music_conv.jl halo01 [region=ellipsoid|convex_hull]  (convex_hull gives an EMPTY level-8 mask in this MUSIC2 build: see T3.md)
using MusicLib, HDF5, Printf
include(joinpath(@__DIR__, "common.jl"))
minimg1(d) = d - L_BOX * round(d / L_BOX)
name = ARGS[1]; region = Symbol(length(ARGS) >= 2 ? ARGS[2] : "ellipsoid")
wd = joinpath(WJ, "music", name * (region === :ellipsoid ? "" : "_" * String(region))); mkpath(wd)
ids = Int.(h5open(f -> read(f["ids"]), joinpath(NDIR, @sprintf("%s_B%02d.h5", name, round(Int, BZONE))), "r"))      # zone-N (B = 15) lattice sites
# MUSIC masks the level-8 grid in 2^3 blocks by the block CENTRE against the fitted region (expanded by one cell): the exact zone-N fit leaves ~0.4 % of
# the zone-N sites at the edge on level 7.  INFLATE (in h_mesh, default 2) enlarges the point set to all lattice sites with s < R_N + INFLATE*h so
# that every zone-N site is a level-8 particle.  INFLATE = 0 reproduces the exact fit.
const INFLATE = parse(Float64, get(ENV, "T3_INFLATE", "2"))
tg = h5open(joinpath(WG, "targets.h5"), "r"); qc = read(tg[name]["q_c"]); RL = read_attribute(tg[name], "R_L"); close(tg)
RN = RL + BZONE
ptsites = Int[]
for e in 1:NP^3
    q = lattice_q(e)
    s2 = sum(c -> (minimg1(q[c] - qc[c]))^2, 1:3)
    s2 < (RN + INFLATE * H_MESH)^2 && push!(ptsites, e)
end
INFLATE == 0 && @assert Set(ptsites) == Set(ids) "zone-N reconstruction mismatch"
@assert Set(ids) ⊆ Set(ptsites)
say("region points: $(length(ptsites)) lattice sites (zone N: $(length(ids)), R_N = $(round(RN; digits=2)), inflation $(INFLATE) h)")
ptfile = joinpath(wd, "region_points.txt")
open(ptfile, "w") do io
    for e in ptsites
        q = lattice_q(e)
        @printf io "%.10f %.10f %.10f\n" q[1] / L_BOX q[2] / L_BOX q[3] / L_BOX
    end
end
cosmo = music_cosmology("Planck2018EE+BAO+SN"; normalization = 0.8102)      # exactly as music_t2a.jl (the T2a parent)
cosmo = merge(cosmo, (; transfer = "CLASS"))
spec = MusicSpec(; cosmo..., boxlength = L_BOX, zstart = 49.0, levelmin = 6, levelmax = 8,
                 rng = :panphasia, panphasia_descriptor = DESCRIPTOR, format = :arepo, filename = "ic.hdf5", use_2LPT = true,
                 region = region, region_point_file = ptfile)
conf = joinpath(wd, "music.conf"); out = joinpath(wd, "ic.hdf5")
MusicLib.write_config(spec, conf; filename = out, numthreads = 16)
txt = read(conf, String)
txt = replace(txt, "[output]\n" => "[output]\narepo_doubleprec = yes\n")      # Float64 coordinates / velocities
write(conf, txt)
MusicLib.set_threads!(16)
t = @elapsed rc = MusicLib.music_generate_in(conf, wd)
rc == 0 || error("MUSIC failed rc=$rc: " * MusicLib.last_error())
open(joinpath(wd, "music_wall_s.txt"), "w") do io; println(io, t); end
@printf "MUSIC %s done in %.1f s -> %s\n" name t out
