# Cached needed-tile sets D[L] (mask_tiles) of a run: build_D(ICS, noisedir, lmax, lsp, B, H) -> (D, geo-like Dict L => (n, off))
using Serialization, SHA, Printf
include(joinpath(@__DIR__, "sp_geom.jl"))
function build_D(ICS, noisedir, lmax, lsp, B, H; geo)
    m2 = read_m2g_meta(noisedir)
    gkey = bytes2hex(sha1(join((ICS, stat(ICS).mtime, stat(ICS).size, lmax, lsp, B, H, noisedir, stat(joinpath(noisedir, "meta.txt")).mtime), "|")))
    gfile = joinpath(get(ENV, "M2G_GEOCACHE", "/zpool/nvme/data/tabel_scratch/music_gpu_port/sparse_l28/geocache"), gkey * ".jls")
    if isfile(gfile)
        println("[geometry] tile sets from cache ", gfile); return Serialization.deserialize(gfile)
    end
    dt = test_layout(ICS, lmax)
    cells = Dict(L => local_cells(m2, dt, L) for L in lsp:lmax)
    D = mask_tiles(L -> cells[L], geo, lsp, lmax, B, H)
    mkpath(dirname(gfile)); Serialization.serialize(gfile, D)
    return D
end
