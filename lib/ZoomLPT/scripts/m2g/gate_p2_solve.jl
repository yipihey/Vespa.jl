# gates 1,3,4,5 of P2.  julia gate_p2_solve.jl <dumpdir> [T=Float32|Float64] [lpt=1|2] [profile=0|1]
include(joinpath(@__DIR__, "p2_common.jl"))
using KernelAbstractions, CUDA
const T = ARGS[2] == "Float64" ? Float64 : Float32
const LPT = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 1
const PROF = length(ARGS) >= 4 && ARGS[4] == "1"
backend = CUDABackend()
length(ARGS) >= 5 && (MG_.SMOOTHER[] = Symbol(ARGS[5]))
refdir = ARGS[1]
geo = read_meta(refdir)
spin(be) = (s = CUDA.stream(); while !CUDA.isdone(s); end)
ftag, utag = LPT == 1 ? ("f", "u1") : ("src2", "u2")
mg = MG_.make_mg(backend, T, 7, 16, geo)
for L in 7:16
    MG_.set_f!(mg, L, readref(refdir, ftag, L, geo[L]))
end
# MUSIC cycle log of this solve
function music_hist(refdir, which)
    cyc = Vector{Vector{Tuple{Float64,Float64}}}(); cur = nothing; on = false
    for l in eachline(joinpath(refdir, "log.txt"))
        startswith(l, "S solve") && (on = occursin(which, l); continue)
        on || continue
        p = split(l)
        if startswith(l, "M   level"); push!(cur, (parse(Float64, p[5]), parse(Float64, p[7])))
        elseif startswith(l, "M cycle_err"); push!(cyc, cur); cur = nothing
        end
        if startswith(l, "M   level") && cur === nothing; end
    end
    cyc
end
function music_hist2(refdir, which)
    cyc = Vector{Vector{Tuple{Float64,Float64}}}(); cur = Tuple{Float64,Float64}[]; on = false
    for l in eachline(joinpath(refdir, "log.txt"))
        if startswith(l, "S solve"); on = occursin(which, l); continue; end
        on || continue
        p = split(l)
        if startswith(l, "M   level"); push!(cur, (parse(Float64, p[5]), parse(Float64, p[7])))
        elseif startswith(l, "M cycle_err"); push!(cyc, cur); cur = Tuple{Float64,Float64}[]
        end
    end
    cyc
end
mh = music_hist2(refdir, LPT == 1 ? "1LPT" : "2LPT")
println("== P2 solve: T=$T LPT=$LPT; MUSIC cycles = $(length(mh))")
# --- gate 1: operator parity from MUSIC's converged u (with ghosts) --------------------------------------------------
if LPT == 1
    fpost = Dict(L => readref(refdir, "f_postsolve", L, geo[L]) for L in 7:16)
    println("== gate 1: operator parity  r = apply(u1_gh)/h2 + f_postsolve  (GPU $T of rounded input vs Float64 CPU of the same input)")
    for L in 7:16
        g = geo[L]; ug = readref(refdir, "u1_gh", L, g; gh=true)
        uT = T.(ug); copyto!(mg.u[L+1], uT); MG_.set_f!(mg, L, fpost[L])
        out = KernelAbstractions.zeros(backend, T, g.n[3], g.n[2], g.n[1])
        h2 = exp2(-2.0 * L)
        MG_.k_applyfield!(backend, 64)(out, mg.u[L+1], mg.f[L+1], T(h2), g.n[1], g.n[2], g.n[3]; ndrange=(g.n[3], g.n[2], g.n[1]))
        KernelAbstractions.synchronize(backend)
        r32 = Float64.(Array(out))
        u64 = Float64.(uT); f64 = Float64.(T.(fpost[L]))
        nx, ny, nz = g.n
        r64 = Array{Float64}(undef, nz, ny, nx)
        Threads.@threads for i in 1:nx
            for j in 1:ny, k in 1:nz
                ii, jj, kk = i-1, j-1, k-1
                S(a,b,c) = lc(u64, ii+a, jj+b, kk+c)
                s3 = S(-3,0,0)+S(3,0,0)+S(0,-3,0)+S(0,3,0)+S(0,0,-3)+S(0,0,3)
                s2 = S(-2,0,0)+S(2,0,0)+S(0,-2,0)+S(0,2,0)+S(0,0,-2)+S(0,0,2)
                s1 = S(-1,0,0)+S(1,0,0)+S(0,-1,0)+S(0,1,0)+S(0,0,-1)+S(0,0,1)
                r64[k,j,i] = (2s3-27s2+270s1-1470*S(0,0,0))/180/h2 + f64[k,j,i]
            end
        end
        # exact Float64 MUSIC data (unrounded) -> mean|res| and mean|res/u|, level 16 vs MUSIC log
        du = sqrt(mean(abs2, r32 .- r64)); rf = sqrt(mean(abs2, r64)); fr = sqrt(mean(abs2, f64))
        uin = sqrt(mean(abs2, u64[NB+1:end-NB,NB+1:end-NB,NB+1:end-NB]))
        @printf("  L%02d rms(r32-r64)/rms(f) = %.2e   /(18|u|/h2) = %.2e   (rms r64/rms f = %.2e)\n", L, du/fr, du/(18*uin/h2), rf/fr)
    end
    # Float64 residual statistics through the device kernel (Float64 arithmetic) vs MUSIC's final-cycle log numbers
    mgd = MG_.make_mg(backend, Float64, 7, 16, geo)
    L = 16; copyto!(mgd.u[L+1], readref(refdir, "u1_gh", L, geo[L]; gh=true)); MG_.set_f!(mgd, L, readref(refdir, "f", L, geo[L]))
    rs = MG_.reduce_stats(MG_.residual_stats(mgd, L))
    @printf("  L16 Float64 device: mean|res| %.6e  rel_err %.6e   MUSIC log (cycle 4): %.6e %.6e\n", rs[1], rs[2], mh[end][end][1], mh[end][end][2])
    mgd = nothing
end
# --- gate 3/4: full solve ---------------------------------------------------------------------------------------------
for L in 7:16; MG_.set_f!(mg, L, readref(refdir, ftag, L, geo[L])); end
hist = Vector{Vector{Tuple{Float64,Float64}}}()
t0 = time(); niter, err = MG_.solve!(mg; hist, syncf=spin); t1 = time() - t0
println("== solve: $niter cycles (MUSIC $(length(mh))), final err $(@sprintf("%.3e", err)), wall (first, incl. compile) $(round(t1, digits=2)) s")
for c in 1:max(length(hist), length(mh))
    @printf("  cycle %d  mine %s   MUSIC %s\n", c, c <= length(hist) ? @sprintf("%.3e", maximum(s -> s[2], hist[c])) : "-", c <= length(mh) ? @sprintf("%.3e", maximum(s -> s[2], mh[c])) : "-")
end
println("  per-level final-cycle rel_err (mine | MUSIC):")
for (i, L) in enumerate(7:16)
    @printf("    L%02d  %.3e | %.3e    mean|res| %.3e | %.3e\n", L, hist[end][i][2], mh[end][i][2], hist[end][i][1], mh[end][i][1])
end
println("== gate 3/4: $utag per level, interior rel rms vs MUSIC; f restored vs MUSIC f_postsolve")
ok = true
for L in 7:16
    g = geo[L]; nx, ny, nz = g.n
    ref = readref(refdir, utag, L, g)
    mine = Float64.(Array(mg.u[L+1])[NB+1:NB+nz, NB+1:NB+ny, NB+1:NB+nx])
    r = relrms(mine, ref)
    fpr = LPT == 1 ? relrms(Float64.(Array(mg.f[L+1])[NB+1:NB+nz, NB+1:NB+ny, NB+1:NB+nx]), readref(refdir, "f_postsolve", L, g)) : NaN
    pass = r <= 1e-5; global ok &= pass
    @printf("  L%02d u rel_rms %.3e max|d|/max|ref| %.3e  f_post %.2e  %s\n", L, r, maximum(abs, mine .- ref)/maximum(abs, ref), fpr, pass ? "PASS" : "FAIL")
end
println(ok ? "GATE u PASS" : "GATE u FAIL")
# --- gate 5: timing -----------------------------------------------------------------------------------------------
function timed(label; kw...)
    ts = Float64[]
    for rep in 1:3
        for L in 7:16; MG_.set_f!(mg, L, readref(refdir, ftag, L, geo[L])); end
        CUDA.synchronize()
        t00 = time(); MG_.solve!(mg; syncf=spin, kw...); push!(ts, time() - t00)
    end
    println("== wall per solve [$label] (all cycles + per-cycle convergence sync, f already on device): ", join([@sprintf("%.3f s", t) for t in ts], ", "))
end
timed("stream launches")
# the V-cycle launch sequence is data independent: capture one cycle in a CUDA graph and replay it (kills ~60k launch latencies)
gr = CUDA.capture(() -> MG_.twogrid!(mg, mg.lmax)); ex = CUDA.instantiate(gr)
timed("CUDA graph per cycle"; cycle = () -> CUDA.launch(ex))
# graph-solve accuracy check
for L in 7:16; MG_.set_f!(mg, L, readref(refdir, ftag, L, geo[L])); end
nit, er = MG_.solve!(mg; syncf=spin, cycle = () -> CUDA.launch(ex))
rr = [relrms(Float64.(Array(mg.u[L+1])[NB+1:NB+geo[L].n[3], NB+1:NB+geo[L].n[2], NB+1:NB+geo[L].n[1]]), readref(refdir, utag, L, geo[L])) for L in 7:16]
println("graph solve: $nit cycles, max per-level u rel_rms vs MUSIC = ", @sprintf("%.3e", maximum(rr)))
if PROF
    for L in 7:16; MG_.set_f!(mg, L, readref(refdir, ftag, L, geo[L])); end
    CUDA.synchronize()
    prof = CUDA.@profile MG_.solve!(mg; syncf=spin)
    show(stdout, prof)
    println()
end
println("===== DONE =====")
