# test_evolve_wset.jl — M21 S3b-2b: the nested DM working set under a root step of the two-fluid zoom (`gaszoom_evolve_step!(...; wset = true)`, evolve_wset.jl; SPEC.md Amendment 8).  CPU, root 32^3, 3 levels.
#   F1  nested == not nested (P_l = W at every level, `wnest = false`): all fields and particles bitwise (1 thread), free steps on >= 3 levels; negative control: margin 0 must differ or fail F2.
#   F2  (test mode) at every solve time of a level >= l_w the DM deposit of W == the deposit of ALL particles predicted to the same time, bitwise per cell.
#   F3  free steps (large root step, W by need) against small global steps (2a, one_step = true, every level needs one): rms differences of gas velocity, density, DM displacement and velocity <= 2 % of the rms
#       change over the run; halving all eta must not increase them; control: free steps with all DM on the root step (W empty) reported beside it.
#       The gas is compared on leaf cells >= 3 root cells from the box edge (whole-box values printed; SPEC Amendment 9).
#   F4  one step per level, l_w = 1 forced vs W empty.  K2 from the final solve (test switch `wk2final`): the difference falls by >= 3 per halving above the rounding floor.  Production order (K2 before the
#       children, first order): the DM velocity difference falls by >= 1.8 per halving.  Production, all quantities: <= 1e-3 of the change at the smallest step.  (SPEC Amendment 9)
#   F5  total momentum of gas + DM of the F3 runs, reported.
# BAM_EW_SEL selects tests (default all); BAM_EW_FULL=1 runs the long variants (F3: 2 root steps of 0.08; F4: three step sizes).
const BA = BlockAMR
if !@isdefined(_ez_make)
    let t = readlines(joinpath(@__DIR__, "test_evolve_zoom.jl")); i = findfirst(startswith("for BE in BACKENDS"), t)
        include_string(Main, join(t[1:i-1], "\n"))
    end
end

_ew_make(; kw...) = _ez_make(; attach = true, giso = -0.05f0, e = 1.0e-4, nl = 3, nreg = 6, vamp = 1e-2, n = 60_000, sig = 0.02, kw...)      # sig: the clump must be dense enough for level 3
_ew_state(g) = merge(_ez_state(g), Dict{Symbol,Any}(:gas => _ev_state(g.hier), :dmv => Array(g.hz.parts.vx)))
_ew_same(a, b) = all(k -> isequal(a[k], b[k]), keys(a))
function _ew_fields(g)
    f = _ez_gasfields(g); hp = g.hz.parts
    return merge(f, (; px = Float64.(Array(hp.px)), py = Float64.(Array(hp.py)), pz = Float64.(Array(hp.pz))))
end
_ew_dmdisp(f) = vcat(f.px, f.py, f.pz)
_ew_dmv(f) = vcat(f.pvx, f.pvy, f.pvz)
function _ew_mom(g)
    c = _ev_cells(g.hier); m = Float64.(Array(g.hz.parts.px)) .* 0; mass = Float64.(Array(g.hz.mass))
    gas = (sum(c.ρ .* c.u .* c.dV), sum(c.ρ .* c.v .* c.dV), sum(c.ρ .* c.w .* c.dV))
    dm = (sum(mass .* Float64.(Array(g.hz.parts.vx))), sum(mass .* Float64.(Array(g.hz.parts.vy))), sum(mass .* Float64.(Array(g.hz.parts.vz))))
    return (; gas, dm)
end

for BE in BACKENDS
BE === :cpu || continue
sel(n) = (s = get(ENV, "BAM_EW_SEL", "all"); s == "all" || occursin(n, s))
det = Threads.nthreads() == 1
full = get(ENV, "BAM_EW_FULL", "0") == "1"

sel("F1") && @testset "F1/F2 nested == not nested; deposit of W == deposit of all particles [$BE]" begin
    det || @info "F1: bitwise needs one thread"
    dlna = parse(Float64, get(ENV, "BAM_EW_DLNA", "0.16")); a1 = 0.02 * exp(dlna)
    step!(g; lw = 1, a = a1, kw...) = BA.gaszoom_evolve_step!(g, a; wset = true, lw_force = lw, kw...)
    # F1: l_w = 1; the control is the NESTED path with margin 0 (without nesting only W is selected, and level 1 holds every particle: a margin of 0 changes nothing there)
    gA = _ew_make(); gB = _ew_make(); gC = _ew_make()
    @test all(l -> !isempty(gA.hier.levels[l + 1].live), 0:3)
    step!(gA; wnest = false); step!(gB; wnest = true); step!(gC; wnest = true, wmargin = 0.0)
    h = gA.hier
    @info "F1 steps per level" nstep = Int.(h.nstep[1:4])
    @test h.nstep[2] >= 2 && h.nstep[3] > h.nstep[2] && h.nstep[4] > h.nstep[3]            # free steps on three levels
    sB = BA.wset_stats(gB); np = length(gB.hz.parts.px)
    @info "F1 nested set sizes" np sizes = Dict(k => extrema(v) for (k, v) in sB.sizes)
    @test maximum(sB.sizes[3]) < np                                                          # the nested set of level 3 is a real subset
    stA = _ew_state(gA); stB = _ew_state(gB); stC = _ew_state(gC)
    if det
        @test _ew_same(stA, stB)                                                              # F1
        @test !_ew_same(stA, stC)                                                             # control
    end
    # F2: l_w = 3 and a root step of 0.04: over 0.16 the margin (motion during the whole root step) reaches every particle of the clump; control: margin 0 must miss particles
    gD = _ew_make(); gE = _ew_make(); a2 = 0.02 * exp(0.04)
    step!(gD; lw = 3, a = a2, wnest = false, wcheck = true); step!(gE; lw = 3, a = a2, wnest = false, wcheck = true, wmargin = 0.0)
    sD = BA.wset_stats(gD); sE = BA.wset_stats(gE)
    @info "F2" sizes = sD.sizes stats = sD.stats control_sizes = sE.sizes control_stats = sE.stats
    @test sD.stats[:chk_solves] > 0 && sD.stats[:chk_cells] == 0
    @test maximum(sD.sizes[3]) < np
    @test sE.stats[:chk_cells] > 0
end

sel("F3") && @testset "F3/F5 free steps with the working set vs small global steps [$BE]" begin
    dtot = full ? 0.16 : 0.08; nc = full ? 2 : 1; nref = full ? 64 : 32
    a0 = 0.02
    # the reference step must need one step on every level
    gp = _ew_make(); BA.gaszoom_evolve_step!(gp, a0 * exp(dtot / nref); one_step = false)
    @test all(==(1), Int.(gp.hier.nstep[1:4]))
    function run(n, dl; kw...)
        g = _ew_make(); f0 = _ew_fields(g); m0 = _ew_mom(g)
        for k in 1:n; BA.gaszoom_evolve_step!(g, a0 * exp(dl * k / n); kw...); end
        return f0, _ew_fields(g), g, m0, _ew_mom(g)
    end
    f0, fr, gr, m0, mr = run(nref, dtot; one_step = true)
    # gas compared >= 3 root cells inside the box (level 1 starts 4 cells in: this keeps one layer of root cells): the zero-gradient outer edge of this box is first order in the root step whatever the levels do, and production resets the gas there (SPEC Amendment 9)
    cc = _ev_cells(gr.hier); edge(x) = (i = floor(Int, x / BA.level_dx(gr.hier, 0)); min(i, 31 - i))
    inn = [min(edge(cc.x[i]), edge(cc.y[i]), edge(cc.z[i])) >= 3 for i in eachindex(cc.x)]
    @test length(inn) == length(fr.D) && isequal(fr.D, cc.ρ) && 0 < count(inn) < length(inn) && count(inn .& (cc.l .== 0)) == 26^3 - 24^3 && minimum(edge, cc.x) == 0 && maximum(edge, cc.x) == 15
    r0 = inn .& (cc.l .== 0)                                                                  # the root cells among them, also held to 2 % on their own
    rm(x) = _ez_rms(x)
    chg = (; vx = rm(fr.vx[inn]), D = rm(fr.D[inn] .- f0.D[inn]), dx = rm(_ew_dmdisp(fr) .- _ew_dmdisp(f0)), dv = rm(_ew_dmv(fr) .- _ew_dmv(f0)))
    root(fn) = (; vx = rm(fn.vx[r0] .- fr.vx[r0]) / chg.vx, D = rm(fn.D[r0] .- fr.D[r0]) / chg.D)
    whole(fn) = (; vx = rm(fn.vx .- fr.vx) / rm(fr.vx), D = rm(fn.D .- fr.D) / rm(fr.D .- f0.D))
    dif(fn) = (; vx = rm(fn.vx[inn] .- fr.vx[inn]) / chg.vx, D = rm(fn.D[inn] .- fr.D[inn]) / chg.D, dx = rm(_ew_dmdisp(fn) .- _ew_dmdisp(fr)) / chg.dx, dv = rm(_ew_dmv(fn) .- _ew_dmv(fr)) / chg.dv)
    _, fc, gc, _, mc = run(nc, dtot; wset = true)
    ws = BA.wset_stats(gc)
    _, fh, gh, _, _ = run(nc, dtot; wset = true, eta_acc = 0.15, eta_ff = 0.015, eta_x = 0.2)
    wh = BA.wset_stats(gh)
    _, fo, go, _, mo = run(nc, dtot; wset = false)
    dc = dif(fc); dh = dif(fh); do_ = dif(fo)
    @info "F3 (relative to the rms change over the run)" lw = ws.lw sizes = ws.sizes lowsteps = get(ws.stats, :lowsteps, 0.0) nstep_cand = Int.(gc.hier.nstep[1:4]) nstep_ref = Int.(gr.hier.nstep[1:4]) default_eta = dc halved_eta = dh W_empty_control = do_ root_layer = root(fc) root_layer_halved = root(fh) whole_box_gas = whole(fc) lw_halved = wh.lw
    @test ws.lw >= 1                                                                          # a working set was really used
    @test all(x -> x <= 0.02, values(dc))
    @test all(x -> x <= 0.02, values(dh))
    @test all(x -> x <= 0.02, values(root(fc))) && all(x -> x <= 0.02, values(root(fh)))
    @test all(k -> getfield(dh, k) <= getfield(dc, k) * (1 + 1e-6), keys(dc))                  # halving all eta must not increase it
    @info "F5 total momentum, change over the run (gas, DM)" ref = (; gas = mr.gas .- m0.gas, dm = mr.dm .- m0.dm) free_W = (; gas = mc.gas .- m0.gas, dm = mc.dm .- m0.dm) free_noW = (; gas = mo.gas .- m0.gas, dm = mo.dm .- m0.dm)
    @test all(isfinite, vcat(collect(mr.gas), collect(mr.dm), collect(mc.gas), collect(mc.dm)))
end

sel("K6") && @testset "K6 (S4) root step halved: free steps with the working set [$BE]" begin
    dtot = full ? 0.16 : 0.08; n0 = full ? 2 : 1; a0 = 0.02
    function run(n)
        g = _ew_make(); f0 = _ew_fields(g)
        for k in 1:n; BA.gaszoom_evolve_step!(g, a0 * exp(dtot * k / n); wset = true); end
        return f0, _ew_fields(g), g
    end
    f0, f1, g1 = run(n0); _, f2, g2 = run(2n0)
    cc = _ev_cells(g2.hier); edge(x) = (i = floor(Int, x / BA.level_dx(g2.hier, 0)); min(i, 31 - i))
    inn = [min(edge(cc.x[i]), edge(cc.y[i]), edge(cc.z[i])) >= 3 for i in eachindex(cc.x)]       # the same cells as F3
    rm(x) = _ez_rms(x)
    d = (; vx = rm(f1.vx[inn] .- f2.vx[inn]) / rm(f2.vx[inn]), D = rm(f1.D[inn] .- f2.D[inn]) / rm(f2.D[inn] .- f0.D[inn]),
           dx = rm(_ew_dmdisp(f1) .- _ew_dmdisp(f2)) / rm(_ew_dmdisp(f2) .- _ew_dmdisp(f0)), dv = rm(_ew_dmv(f1) .- _ew_dmv(f2)) / rm(_ew_dmv(f2) .- _ew_dmv(f0)))
    @info "K6 change when the root step is halved, relative to the rms change over the run" dtot steps = (n0, 2n0) nstep = (Int.(g1.hier.nstep[1:4]), Int.(g2.hier.nstep[1:4])) d
    @test all(x -> x <= 0.02, values(d))
end

sel("F4") && @testset "F4 one step per level: l_w = 1 forced vs W empty [$BE]" begin
    dlna = parse(Float64, get(ENV, "BAM_EW_F4DLNA", "0.04")); ns = full ? (2, 4, 8) : (1, 2)
    run(path, n; pert = false) = begin
        g = _ew_make()
        if pert; rng = Xoshiro(5); for l in g.hier.levels; l.D .*= 1.0f0 .+ 6.0f-8 .* rand(rng, (-1.0f0, 1.0f0), length(l.D)); end; end
        f0 = _ew_fields(g)
        for k in 1:n
            an = 0.02 * exp(dlna * k / n)
            path === :ref ? BA.gaszoom_evolve_step!(g, an; one_step = true) : BA.gaszoom_evolve_step!(g, an; one_step = true, wset = true, lw_force = 1, wk2final = path === :fin)
        end
        (f0, _ew_fields(g))
    end
    dif = Float64[]; dfi = Float64[]; flo = Float64[]; chg = nothing
    for n in ns
        f0, fr = run(:ref, n); _, fn = run(:new, n); _, ff = run(:fin, n)
        if full
            p0, fp = run(:ref, n; pert = true)
            push!(flo, _ez_rms(fp.vx .- fr.vx), _ez_rms((fp.D .- p0.D) .- (fr.D .- f0.D)), _ez_rms(_ew_dmv(fp) .- _ew_dmv(fr)))
        end
        chg = (; vx = _ez_rms(fr.vx), D = _ez_rms(fr.D .- f0.D), pv = _ez_rms(_ew_dmv(fr) .- _ew_dmv(f0)))
        d = (; vx = _ez_rms(fn.vx .- fr.vx), D = _ez_rms(fn.D .- fr.D), pv = _ez_rms(_ew_dmv(fn) .- _ew_dmv(fr)))
        df = (; vx = _ez_rms(ff.vx .- fr.vx), D = _ez_rms(ff.D .- fr.D), pv = _ez_rms(_ew_dmv(ff) .- _ew_dmv(fr)))
        @info "F4" dlna nroot = n d d_k2final = df floor = full ? Tuple(flo[end-2:end]) : nothing chg ratio = (vx = d.vx / chg.vx, D = d.D / chg.D, pv = d.pv / chg.pv)
        push!(dif, d.vx, d.D, d.pv); push!(dfi, df.vx, df.D, df.pv)
    end
    @test all(isfinite, dif) && all(isfinite, dfi)
    if full
        d = reshape(dif, 3, :); e = reshape(dfi, 3, :); fl = reshape(flo, 3, :); nr = zeros(Int, 3)
        for q in 1:3, i in 1:size(d, 2)-1
            e[q, i + 1] <= 2 * fl[q, i + 1] && continue
            nr[q] += 1; @test e[q, i] / e[q, i + 1] >= 3                                  # K2 from the final solve: second order
        end
        @test nr[3] >= 1                                                                       # the DM velocity ratio was really tested
        for i in 1:size(d, 2)-1; @test d[3, i] / d[3, i + 1] >= 1.8; end                       # production order (K2 before the children): first order, small
        @info "F4: ratios asserted (gas velocity, density, DM velocity)" nr
        @test d[1, end] <= 1e-3 * chg.vx && d[2, end] <= 1e-3 * chg.D && d[3, end] <= 1e-3 * chg.pv
    end
end
end
