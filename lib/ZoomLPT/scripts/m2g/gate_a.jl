# P6b Gate A: streamed run_ic_stream! (tiny device-cache budget) vs the device-resident run_ic! on the 10-level reference: bitwise identical u1, u2, x, v.
#   julia gate_a.jl <ref dump dir> <Float64|Float32 (mg/u type)> <budget factor (x largest padded level array)>
include(joinpath(@__DIR__, "p34_common.jl"))
include(joinpath(@__DIR__, "cuda_hooks.jl"))
refdir = ARGS[1]; Tm = ARGS[2] == "Float32" ? Float32 : Float64; bf = parse(Float64, ARGS[3])
be = CUDABackend(); geo = read_meta(refdir); lmin, lmax = 7, 16; Ls = lmin:lmax
const M = M2GIC.M2GMG.M2GStore
vfact = 789.2394975265
g = geo[lmax]
bmax = maximum(L -> prod(MG_.dims(geo[L])) * sizeof(Tm), Ls)
println("== Gate A mg type $Tm, largest level $(bmax/2^20) MiB, budget factor $bf")
fdat = Dict(L => Float64.(Float32.(readref(refdir, "f", L, geo[L]))) for L in Ls)
spin = be -> (s = CUDA.stream(); while !CUDA.isdone(s); end)
bits(a) = a isa Array{Float64} ? reinterpret(UInt64, a) : reinterpret(UInt32, a)
same(a, b) = size(a) == size(b) && bits(a) == bits(b)
# ---- resident
hy = M2GIC.make_hybrid(be, Float32, maximum(g.n))
mg = MG_.make_mg(be, Tm, lmin, lmax, geo)
outx = [Dict(L => KernelAbstractions.zeros(be, Float32, size(mg.u[L+1])...) for L in Ls) for c in 1:3]
outv = [Dict(L => KernelAbstractions.zeros(be, Float32, size(mg.u[L+1])...) for L in Ls) for c in 1:3]
keep = Dict()
for L in Ls; MG_.set_f!(mg, L, Tm.(fdat[L])); end
nr = M2GIC.run_ic!(mg, geo, hy, vfact, outx, outv; keep, solve_kw=(; syncf=spin))
R = Dict{Any,Any}()
for L in Ls
    R[(:u1d, L)] = Array(keep[:u1d][L]); R[(:u2, L)] = Array(keep[:u2][L]); R[(:f2, L)] = Array(keep[:f2][L])
    for c in 1:3; R[(:x, c, L)] = Array(outx[c][L]); R[(:v, c, L)] = Array(outv[c][L]); end
end
mg = nothing; outx = nothing; outv = nothing; keep = nothing; hy = nothing; GC.gc(); CUDA.reclaim()
println("resident done, cycles $nr")
# ---- streamed
hk = CudaHooks(); store = M.Cache(hk, Int(round(bf * bmax)))
mg = MG_.make_mg(be, Tm, lmin, lmax, geo; store)
for L in Ls; MG_.set_f!(mg, L, Tm.(fdat[L])); end
mkh = () -> M2GIC.make_hybrid(be, Float32, maximum(g.n))
fh = hy -> (CUDA.unsafe_free!(hy.cube); CUDA.unsafe_free!(hy.Fc); GC.gc())
t0 = time()
ns, outx, outv, ex = M2GIC.run_ic_stream!(mg, geo, store, mkh, vfact; solve_kw=(; syncf=spin), freehybrid=fh)
println("streamed wall $(round(time()-t0, digits=2)) s, cycles $ns")
ok = ns == nr
function chk(name, a, b)
    s = same(a, b); global ok &= s
    s || println("  MISMATCH $name  max|d| = $(maximum(abs.(Float64.(a) .- Float64.(b))))")
    return s
end
for L in Ls
    r = (chk("u1d L$L", M.host_get!(ex.u1, L), R[(:u1d, L)]), chk("u2 L$L", M.host_get!(ex.u2, L + 1), R[(:u2, L)]), chk("f2 L$L", M.host_get!(ex.f2, L), R[(:f2, L)]))
    for c in 1:3
        chk("x$c L$L", M.host_get!(outx[c], L), R[(:x, c, L)]); chk("v$c L$L", M.host_get!(outv[c], L), R[(:v, c, L)])
    end
end
st = M.stats(store)
println("cache stats: ", join(["$k=$(round(v, digits=3))" for (k, v) in sort(collect(st))], " "))
println(ok ? "GATE A PASS (bitwise identical u1d, u2, f2, x, v; cycles equal)" : "GATE A FAIL")
println("===== EXIT $(ok ? 0 : 1) =====")
