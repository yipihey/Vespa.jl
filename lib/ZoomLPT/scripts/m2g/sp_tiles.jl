# Cached needed-tile sets D[L] (mask_tiles) of a run: build_D(ICS, noisedir, lmax, lsp, B, H) -> (D, geo-like Dict L => (n, off))
using Serialization, SHA, Printf
include(joinpath(@__DIR__, "sp_geom.jl"))
function build_D(ICS, noisedir, lmax, lsp, B, H; geo, covlow::Int=parse(Int, get(ENV, "M2G_COVLOW", "0")))
    m2 = read_m2g_meta(noisedir)
    gkey = bytes2hex(sha1(join((ICS, stat(ICS).mtime, stat(ICS).size, lmax, lsp, B, H, covlow, noisedir, stat(joinpath(noisedir, "meta.txt")).mtime), "|")))
    gfile = joinpath(get(ENV, "M2G_GEOCACHE", "/zpool/nvme/data/tabel_scratch/music_gpu_port/sparse_l28/geocache"), gkey * ".jls")
    if isfile(gfile)
        println("[geometry] tile sets from cache ", gfile); return Serialization.deserialize(gfile)
    end
    dt = test_layout(ICS, lmax)
    cells = Dict(L => local_cells(m2, dt, L) for L in lsp:lmax)
    D = mask_tiles(L -> cells[L], geo, lsp, lmax, B, H)
    # covering tiles (levels lsp..covlow): the cells of level L under the level-(L+1) Poisson box, whose f is the RESTRICTION of the finer level in the dense solve (FAS covered cells); without them the
    # ring between the needed set and the finer box keeps the coarse f, a coherent dipole difference that shows up as a rigid shift of the whole zoom region (cmp: raw bulk shift 1.9e-3 -> see M2G_COVLOW)
    for L in lsp:min(covlow, lmax - 1)
        off = geo[L+1].off; n1 = geo[L+1].n; nt = ntuple(a -> cld(geo[L].n[a], B), 3)
        lo = ntuple(a -> max(off[a], 0) ÷ B, 3); hi = ntuple(a -> min(off[a] + n1[a] ÷ 2 - 1, geo[L].n[a] - 1) ÷ B, 3)
        for z in lo[3]:hi[3], y in lo[2]:hi[2], x in lo[1]:hi[1]; push!(D[L], (x, y, z)); end
    end
    mkpath(dirname(gfile)); Serialization.serialize(gfile, D)
    return D
end
