# P3 gates from MUSIC's own u1_gh / f (isolates P3 from P2).  julia gate_p3.jl <dump> [FFTtype=Float32]
include(joinpath(@__DIR__, "p34_common.jl"))
refdir = ARGS[1]; TF = length(ARGS) >= 2 && ARGS[2] == "Float64" ? Float64 : Float32
be = CUDABackend(); geo = read_meta(refdir); lmin, lmax = 7, 16
println("== P3 gates, hybrid FFT type $TF")
worst = Dict("gradFD1" => 0.0, "hyb1" => 0.0, "grad1" => 0.0)
for c in 0:2
    for L in lmin:lmax
        g = geo[L]
        u = dev(be, Float64, readref(refdir, "u1_gh", L, g; gh=true))
        out = KernelAbstractions.zeros(be, Float32, size(u)...)
        M2GIC.fd6!(be, out, u, g, L, c)
        r = relrms(inter(out, g), readref(refdir, "gradFD1_$c", L, g)); worst["gradFD1"] = max(worst["gradFD1"], r)
        @printf("  gradFD1 c%d L%02d %.2e\n", c, L, r)
    end
end
g = geo[lmax]; nmax = maximum(g.n)
hy = M2GIC.make_hybrid(be, TF, nmax)
f = dev(be, Float32, pad(readref(refdir, "f", lmax, g)))
u = dev(be, Float64, readref(refdir, "u1_gh", lmax, g; gh=true))
for c in 0:2
    out = KernelAbstractions.zeros(be, Float32, size(f)...)
    M2GIC.hybrid!(hy, out, f, g, c); M2GIC.hyb_scale!(be, out, g, lmax)
    r = relrms(inter(out, g), readref(refdir, "hyb1_$c", lmax, g)); worst["hyb1"] = max(worst["hyb1"], r)
    M2GIC.fd6!(be, out, u, g, lmax, c)
    r2 = relrms(inter(out, g), readref(refdir, "grad1_$c", lmax, g)); worst["grad1"] = max(worst["grad1"], r2)
    @printf("  hyb1 c%d L16 %.2e   grad1 L16 %.2e\n", c, r, r2)
end
println("worst: ", worst)
println("===== DONE =====")
