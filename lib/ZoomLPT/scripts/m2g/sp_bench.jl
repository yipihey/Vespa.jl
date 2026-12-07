# Step 4c bench: load cached f, build sparse geometry (mask), run fixed number of MG cycles of the first field (Dt), report ns/cell/cycle + checksum of u.
#   julia -t 8 --project=../p10 sp_bench.jl <noise dir> <mask> <H> <lsp> <ncycles>      env: M2G_FCACHE (required), M2G_MIXED, M2G_GS, M2G_ICYML, M2G_CUPROF=1 (CUDA.@profile one cycle)
using Printf, Statistics, KernelAbstractions, CUDA, FFTW, Panphasia, Mmap, Serialization
FFTW.set_num_threads(8)
include(joinpath(@__DIR__, "../../src/m2g_ic.jl")); using .M2GIC
include(joinpath(@__DIR__, "../../src/m2g_sparse.jl")); using .M2GSP
import ZoomLPT; const ZL = ZoomLPT
using HDF5: attributes
include(joinpath(@__DIR__, "sp_geom.jl"))
const MG_ = M2GIC.M2GMG
noisedir = ARGS[1]; H = parse(Int, ARGS[3]); lsp = parse(Int, ARGS[4]); ncyc = parse(Int, ARGS[5])
B = 16; MIXED = get(ENV, "M2G_MIXED", "0") == "1"
ICS = get(ENV, "M2G_ICYML", "/zpool/nvme/data/tabel_scratch/deepzoom/gas/maskic/l27/ics.h5")
be = CUDABackend()
c = Serialization.deserialize(joinpath(ENV["M2G_FCACHE"], "f.jls")); lmin = c.lmin; lmax = c.lmax; geoT = c.geo; FH = c.FH
Ls = lmin:lmax
geo = Dict(L => MG_.Geo(geoT[L][1], geoT[L][2]) for L in Ls)
m2 = read_m2g_meta(noisedir)
dt = test_layout(ICS, lmax)
cells = Dict(L => local_cells(m2, dt, L) for L in lsp:lmax)
D = mask_tiles(L -> cells[L], geo, lsp, lmax, B, H)
slev = Dict{Int,M2GSP.SLev}()
for L in lsp:lmax; slev[L] = M2GSP.make_slev(geo[L].n, B, D[L]); end
ncell = sum(L -> haskey(slev, L) ? length(slev[L].it) * B^3 : prod(geo[L].n), Ls)
nstore = sum(L -> haskey(slev, L) ? (length(slev[L].it) + length(slev[L].gt)) * B^3 : prod(geo[L].n), Ls)
@printf("cells interior %.4e stored %.4e\n", ncell, nstore)
mg = M2GSP.make_mgs(be, Float64, lmin, lmax, geo, slev; role=MIXED ? :f64 : :full)
m32 = MIXED ? M2GSP.make_mgs(be, Float32, lmin, lmax, geo, slev; role=:f32) : nothing
for L in Ls
    A = Float64.(FH[:Dt][L])
    haskey(slev, L) ? M2GSP.set_ta!(mg.f[L+1], slev[L], A) : MG_.set_f!(mg, L, A)
end
FH = nothing; GC.gc()
spin() = (s = CUDA.stream(); while !CUDA.isdone(s); end)
solver = MIXED ? ((m; kw...) -> M2GSP.solve_mixed_sp!(m, m32; kw...)) : ((m; kw...) -> M2GSP.solve_sp!(m; kw...))
# warm-up compile with 1 cycle on a throw-away solve, then timed
ENV["M2G_FORCE"] = "1,$(ncyc)"; solver(mg; syncf=be -> spin(), tag="warm")
if get(ENV, "M2G_CUPROF", "0") == "1"
    ENV["M2G_FORCE"] = "1,2"
    pr = CUDA.@profile solver(mg; syncf=be -> spin(), tag="prof"); show(stdout, MIME("text/plain"), pr); println()
    exit(0)
end
empty!(M2GSP.LEVTAB); t = time(); n = solver(mg; syncf=be -> spin(), tag="bench"); tw = time() - t
# per-cycle time is in the [psi] lines; here: total
global chk = 0.0; global chk2 = 0.0
for L in Ls
    d = M2GSP.dat(mg.u[L+1]); s = Float64(sum(d)); global chk += s; global chk2 += Float64(sum(abs2, d))
    @printf("chk L%02d %.17e\n", L, s)
end
@printf("CHECKSUM %.17e %.17e\n", chk, chk2)
@printf("BENCH ncycles %d wall %.3f s  ns/stored-cell/cycle %.3f  ns/interior-cell/cycle %.3f\n", n[1], tw, 1e9 * tw / n[1] / nstore, 1e9 * tw / n[1] / ncell)
if M2GSP.LEVT[]
    ts = 0.0; td = 0.0; cs = 0; cd = 0
    for L in Ls
        t = get(M2GSP.LEVTAB, L, 0.0) / n[1]; n_ = haskey(slev, L) ? (length(slev[L].it) + length(slev[L].gt)) * B^3 : prod(geo[L].n)
        @printf("[levt] L%02d %s %.4e stored cells  %.4f s/cycle  %.2f ns/cell\n", L, haskey(slev, L) ? "sparse" : "dense ", n_, t, 1e9 * t / n_)
        if haskey(slev, L); global ts += t; global cs += n_; else global td += t; global cd += n_; end
    end
    @printf("[levt] SPARSE levels: %.4f s/cycle over %.4e stored cells = %.3f ns/cell/cycle ; dense levels: %.4f s over %.4e = %.3f ns/cell\n", ts, cs, 1e9 * ts / cs, td, cd, 1e9 * td / cd)
end
println("===== DONE =====")
