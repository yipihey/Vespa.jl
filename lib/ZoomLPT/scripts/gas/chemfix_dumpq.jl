# chemfix_dumpq.jl <out.h5> -- Lagrangian offsets q (rel. to target) and tier of every particle in snapshot order (ic.q), for target-particle tracking.  CPU only.
using ZoomLPT, HDF5, TOML
cfg = TOML.parsefile("/zpool/nvme/data/tabel_scratch/deepzoom/gas/n1prep24/run.toml"); ic = ZoomLPT.read_deep_zoom_ics(cfg["ics"])
tier = h5open(cfg["tiers"], "r") do h; Int8.(read(h["tier"])); end
q = ic.q; println(size(q), " ", extrema(q), " R_L ", cfg["R_L"], " L ", cfg["L"])
h5open(ARGS[1], "w") do f; f["q"] = Float32.(q); f["tier"] = tier; end
