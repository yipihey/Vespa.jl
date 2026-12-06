# P4 gates.  julia gate_p4.jl <dump> [FFTtype=Float64] [reps=2]
#  A: src2 from MUSIC's u1_gh (isolates P4 source);  A2: vfact fit from MUSIC's own gradv/hybv/u1_gh,u2_gh;  B: end-to-end f -> x, v (P2+P3+P4)
include(joinpath(@__DIR__, "p34_common.jl"))
refdir = ARGS[1]; TF = length(ARGS) >= 2 && ARGS[2] == "Float32" ? Float32 : Float64
reps = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 2
be = CUDABackend(); geo = read_meta(refdir); lmin, lmax = 7, 16; Ls = lmin:lmax
println("== P4 gates, hybrid FFT $TF")
# ---- A: src2 from u1_gh
u1 = Dict(L => dev(be, Float64, readref(refdir, "u1_gh", L, geo[L]; gh=true)) for L in Ls)
f2 = Dict(L => KernelAbstractions.zeros(be, Float64, size(u1[L])...) for L in Ls)
m = M2GIC.src2_levels!(be, f2, u1, geo, lmin, lmax); KernelAbstractions.synchronize(be)
wA = 0.0
for L in Ls
    r = relrms(inter(f2[L], geo[L]), readref(refdir, "src2", L, geo[L])); global wA = max(wA, r)
    @printf("  src2 (from MUSIC u1_gh) L%02d %.2e\n", L, r)
end
@printf("GATE A src2 worst %.2e (<=1e-6) %s   mean removed %.3e\n", wA, wA <= 1e-6 ? "PASS" : "FAIL", m)
# ---- A2: vfact from MUSIC's dumps at L16
g = geo[lmax]
u1g = u1[lmax]; u2g = dev(be, Float64, readref(refdir, "u2_gh", lmax, g; gh=true))
u1v = u1g .+ u2g .* (6.0 / 7.0)
vf = Float64[]
for c in 0:2
    out = dev(be, Float32, pad(readref(refdir, "hybv_$c", lmax, g)))
    M2GIC.fd6!(be, out, u1v, g, lmax, c)
    a = inter(out, g); b = readref(refdir, "gradv_$c", lmax, g)
    push!(vf, sum(a .* b) / sum(a .* a))
end
vfact = vf[1]
@printf("vfact fit per comp: %s  (using %.10g)\n", string(vf), vfact)
# ---- B: end-to-end
hy = M2GIC.make_hybrid(be, TF, maximum(g.n))
mg = MG_.make_mg(be, Float64, lmin, lmax, geo)
outx = [Dict(L => KernelAbstractions.zeros(be, Float32, size(mg.u[L+1])...) for L in Ls) for c in 1:3]
outv = [Dict(L => KernelAbstractions.zeros(be, Float32, size(mg.u[L+1])...) for L in Ls) for c in 1:3]
keep = Dict()
spin = be -> (s = CUDA.stream(); while !CUDA.isdone(s); end)
for rep in 1:reps
    for L in Ls; MG_.set_f!(mg, L, Float64.(Float32.(readref(refdir, "f", L, geo[L])))); end
    CUDA.synchronize()
    t0 = time()
    n = M2GIC.run_ic!(mg, geo, hy, vfact, outx, outv; keep, solve_kw=(; syncf=spin))
    tt = time() - t0
    println("-- rep $rep: cycles $n  total wall $(round(tt, digits=3)) s")
    for (nm, t) in M2GIC.stage_table; @printf("   %-28s %8.3f s\n", nm, t); end
end
w = Dict{String,Float64}()
upd(k, r) = (w[k] = max(get(w, k, 0.0), r))
for L in Ls
    gL = geo[L]
    upd("u1", relrms(inter(keep[:u1v][L], gL) .* 0 .+ 0, ones(1)) * 0)  # placeholder removed below
end
empty!(w)
# intermediates: u1v = u1 + 6/7 u2 vs combination of dumps ; f2 ; u2
for L in Ls
    gL = geo[L]
    upd("src2 e2e", relrms(inter(keep[:f2][L], gL), readref(refdir, "src2", L, gL)))
    upd("u2 e2e", relrms(inter(keep[:u2][L], gL), readref(refdir, "u2", L, gL)))
    upd("u1v e2e", relrms(inter(keep[:u1v][L], gL), readref(refdir, "u1v", L, gL)))
end
upd("fv(L16) e2e", relrms(inter(keep[:fvfin], g), readref(refdir, "fv", lmax, g)))
for c in 1:3, L in Ls
    gL = geo[L]
    upd("v e2e", relrms(inter(outv[c][L], gL), readref(refdir, "v_$(c-1)", L, gL)))
    upd("x e2e", relrms(inter(outx[c][L], gL), readref(refdir, "x_$(c-1)", L, gL)))
    @printf("  c%d L%02d  v %.2e  x %.2e\n", c-1, L, relrms(inter(outv[c][L], gL), readref(refdir, "v_$(c-1)", L, gL)), relrms(inter(outx[c][L], gL), readref(refdir, "x_$(c-1)", L, gL)))
end
for (k, v) in sort(collect(w)); @printf("GATE %-14s worst %.2e (<=1e-5) %s\n", k, v, v <= 1e-5 ? "PASS" : "FAIL"); end
println("===== DONE =====")
