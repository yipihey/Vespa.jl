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
if get(ENV, "M2G_DEFTEST", "0") == "1"
    for (L, ns) in ((20, 1), (20, 2), (20, 3), (26, 1), (26, 3))
        u = mg.u[L+1]; u0 = Array(M2GSP.dat(u))
        M2GSP.DEFECT[] = true; M2GSP.smooth!(mg, L, ns); KernelAbstractions.synchronize(be); ud = Array(M2GSP.dat(u))
        copyto!(M2GSP.dat(u), CuArray(u0))
        M2GSP.DEFECT[] = false; M2GSP.smooth!(mg, L, ns); KernelAbstractions.synchronize(be); ur = Array(M2GSP.dat(u))
        m = isfinite.(ur) .& isfinite.(ud) .& isfinite.(u0)
        dd = maximum(abs.((ud .- ur)[m])); du = maximum(abs.((ur .- u0)[m])); mu = maximum(abs.(ur[m]))
        @printf("[deftest] L%d ns%d max|defect-plain| %.3e   max|plain update| %.3e   max|u| %.3e   ratio to update %.3e\n", L, ns, dd, du, mu, dd / du)
        copyto!(M2GSP.dat(u), CuArray(u0))
        if ns == 2 && L == 20
            s = slev[L]; D_ = Array(abs.(ud .- ur)); iset = Set(s.it); deep = 0.0; shallow = 0.0; nd = 0; nsh = 0
            for (sl, t) in enumerate(s.it)
                dm = maximum(filter(isfinite, vec(D_[:, :, :, sl])))
                if all(((t[1] + dx, t[2] + dy, t[3] + dz) in iset) for dx in -1:1, dy in -1:1, dz in -1:1); deep = max(deep, dm); nd += 1; else shallow = max(shallow, dm); nsh += 1; end
            end
            @printf("[deftest] L20 ns2: deep tiles (%d) max diff %.3e ; boundary tiles (%d) max diff %.3e\n", nd, deep, nsh, shallow)
        end
    end
end
if get(ENV, "M2G_GHTEST", "0") == "1"
    for L in (20, 26)
        u = mg.u[L+1]; M2GSP.interp_cf!(mg, L); KernelAbstractions.synchronize(be); u0 = Array(M2GSP.dat(u))
        M2GSP.DEFECT[] = false; M2GSP.smooth!(mg, L, 1); KernelAbstractions.synchronize(be)
        u1 = Array(M2GSP.dat(u))
        M2GSP.interp_cf!(mg, L; cubic=false); KernelAbstractions.synchronize(be); u1g = Array(M2GSP.dat(u))     # ghost of u1
        # delta = interior(u1) - interior(u0); ghost of delta via flux pass with zero parent
        d, dl, zp = M2GSP.def_ws!(mg, L)
        M2GSP.zer!(dl); isn = M2GSP.dat(dl); copyto!(isn, CuArray(Float32.(u1 .- u0))); 
        # zero the delta ghost cells: they equal u1_after_smooth_ghost - u0_ghost = (G(u0) - G(u0)) = 0 outside D; interior cells carry delta
        M2GSP.flux_pass!(mg, L, dl, zp); KernelAbstractions.synchronize(be)
        dg = Array(isn); gd = (u1g .- u0)    # plain: ghost(u1) - ghost(u0) (also interior delta)
        m = isfinite.(gd) .& isfinite.(dg)
        df = abs.(gd[m] .- dg[m]); println("[ghtest] L", L, " max|plain ghost delta - lin ghost delta| ", maximum(df), "  max|plain ghost delta| ", maximum(abs.(gd[m])), "  #cells diff>1e-3*max ", count(>(1e-3 * maximum(abs.(gd[m]))), df))
        copyto!(M2GSP.dat(u), CuArray(u0))
    end
end
println("===== DONE =====")
