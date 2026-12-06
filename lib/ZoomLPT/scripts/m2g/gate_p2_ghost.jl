# gate 2: ghost fill. julia gate_p2_ghost.jl <dumpdir> [cuda|cpu]
include(joinpath(@__DIR__, "p2_common.jl"))
using KernelAbstractions
const BE = length(ARGS) >= 2 ? ARGS[2] : "cuda"
BE == "cuda" && (using CUDA)
backend = BE == "cuda" ? CUDABackend() : KernelAbstractions.CPU()
refdir = ARGS[1]
geo = read_meta(refdir)
for T in (Float64, Float32), L in 8:16
    gf = geo[L]; gc = L == 8 ? geo[7] : geo[L-1]
    L == 8 && (gc = geo[7])
    mg = MG_.make_mg(backend, T, 7, 16, geo)
    uc = readref(refdir, "u1_gh", L-1, gc; gh=true); uf = readref(refdir, "u1_gh", L, gf; gh=true)
    # start: ghosts of the fine level zero, interior = MUSIC final interior
    f0 = copy(uf); cls, lay = ghost_class(gf.n)
    f0[cls .> 0] .= 0
    copyto!(mg.u[L], T.(uc)); copyto!(mg.u[L+1], T.(f0))
    MG_.interp_cf!(mg, L); KernelAbstractions.synchronize(backend)
    mine = Float64.(Array(mg.u[L+1]))
    # oracle (Float64 literal serial) only for T==Float64 (once)
    if T == Float64
        orc = copy(f0); oracle_fill!(orc, uc, gf.n, gf.off)
    end
    m = [cls .== c for c in 1:3]
    fmt(x)=@sprintf("%.2e", x)
    s = "T=$T L$L"
    for c in 1:3
        sel = cls .== c
        s *= "  cls$c: mine-vs-MUSIC " * fmt(relrms(mine[sel], uf[sel]))
        T == Float64 && (s *= " orc-vs-MUSIC " * fmt(relrms(orc[sel], uf[sel])) * " mine-vs-orc " * fmt(relrms(mine[sel], orc[sel])))
    end
    println(s); flush(stdout)
end
println("===== EXIT 0 =====")
