# P13a common: parents, scan, catalogue I/O.
using Printf, Statistics, HDF5, Dates, ZoomLPT, StreamFFT
const PP = ZoomLPT.PeakPatch
const OUT = "/zpool/nvme/data/tabel_scratch/deepzoom/p13a"; mkpath(OUT)
const OMEGA_M = 0.3099
const PARENTS = Dict(
    "p10" => (N = 1024, L = 0.5, delta = "/zpool/nvme/data/tabel_scratch/deepzoom/p10/delta_P10_N1024.h5", rmin_cells = 5.0, rmax_cells = 128.0),
    "t4" => (N = 512, L = 1.0, delta = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpL/delta_L1_N512.h5", rmin_cells = 3.5, rmax_cells = 64.0))
say(msg) = (println("[", Dates.format(Dates.now(), "HH:MM:SS"), "] ", msg); flush(stdout))
mpart(par) = PP.RHO_CRIT * OMEGA_M * (par.L / par.N)^3
function save_patches(f, name, p::PP.Patches)
    g = create_group(f, name)
    for fld in (:q, :R, :M, :zc, :nu, :nusc, :delta, :lam, :evec, :isolated, :dlarger, :env5, :env20)
        g[string(fld)] = getfield(p, fld) isa Vector{Bool} ? UInt8.(getfield(p, fld)) : getfield(p, fld)
    end
    attrs(g)["z_end"] = p.z_end; attrs(g)["L"] = p.L; attrs(g)["nrejected"] = p.nrejected
end
function load_patches(path, name)
    h5open(path, "r") do f
        g = f[name]; d = Dict(k => read(g[k]) for k in keys(g)); a = attrs(g)
        return (; z_end = a["z_end"], L = a["L"], (Symbol(k) => v for (k, v) in d)...)
    end
end
