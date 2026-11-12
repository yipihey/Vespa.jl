using ZoomLPT, Printf
const CD = "/zpool/nvme/data/tabel_scratch/deepzoom/p7a/class"
function load_lin(; zstart=1000.0, kmax_ext=1e7)
    bg = LinBackground(joinpath(CD, "p7a_k1e4_background.dat"); Ωc=0.2596, Ωb=0.0489)
    lt = LinTransfer(CD, "p7a_k1e4_", bg; kmax_ext, zmax=zstart)
    return bg, lt
end
