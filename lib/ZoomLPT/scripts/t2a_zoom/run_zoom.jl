# WP-H step 3: the T2a zoom runs (LPT outside and oracle outside).
#   T2A_SET   = frozen | auto | variants      (table directory / oracle data directory, see tables_h.jl)
#   T2A_MODEL = lpt | oracle | both           (default both; variants only run lpt)
#   T2A_RANK/T2A_NPROC job split, T2A_ONLY=halo01,..., T2A_BS=10 (default all), T2A_VARS=o2,o7,unf (variants)
#   T2A_KMFAC (matched kernel M = KMFAC x N, default 4: T1a showed identical results to 8)
# Reference operator = parent's (CIC + FD4, no deconvolution), :spectral_matched isolated kernel, frame_mode = :parent,
# ns_images = true, FFTW.ESTIMATE, exact parent step list, zone-N particles = the parent's ICs of those particles.
# Outputs  WH/runs/<set>/<model>/<target>_B<BB><tag>.h5 : zone-N positions (wrapped) and momenta at z = 1, 0.5, 0, per-step COM, max|x-x_c|
# of zone N, R_valid diagnostics, timing.
using ZoomLPT, HDF5, Printf, Dates, FFTW, Statistics
include(joinpath(@__DIR__, "common_h.jl"))
const ZL = ZoomLPT
const SET = get(ENV, "T2A_SET", "frozen"); const MODELS = get(ENV, "T2A_MODEL", "both") == "both" ? ["lpt", "oracle"] : split(ENV["T2A_MODEL"], ',')   # lpt | oracle | swapA (LPT zone S + ORACLE far field) | swapB (ORACLE zone S + LPT-table far field)
const RANK = parse(Int, get(ENV, "T2A_RANK", "0")); const NPROC = parse(Int, get(ENV, "T2A_NPROC", "1"))
const ONLY = filter(!isempty, split(get(ENV, "T2A_ONLY", ""), ','))
const BSEL = isempty(get(ENV, "T2A_BS", "")) ? BS : parse.(Float64, split(ENV["T2A_BS"], ','))
const VARS = filter(!isempty, split(get(ENV, "T2A_VARS", "o2,o7,unf"), ','))
const KMFAC = parse(Int, get(ENV, "T2A_KMFAC", "4"))
const LIMIT = parse(Int, get(ENV, "T2A_NSTEPS", string(NSTEPS)))
const TDIR = SET == "auto" ? TDIR_A : TDIR_F
const al = step_list()[1:LIMIT+1]; const nst = length(al)
const outk = Dict{Int,Tuple{Int,Float64}}()
for (j, z) in enumerate(OUT_Z)
    i = argmin(abs.(al .- 1 / (1 + z))); abs(al[i] - 1 / (1 + z)) < 1e-12 && (outk[i] = (j, z))
end
minimg1(d) = d - L_BOX * round(d / L_BOX)

# ---- oracle data adapter: S_pos / alm / xc per step from WG/oracle (frozen) or WH/oracle_auto (auto)
function load_oracle(name, B)
    path = joinpath(SET == "auto" ? ODIR_A : joinpath(WG, "oracle"), tname(name, B))
    isfile(path) || error("oracle file missing: $path")
    h5open(path, "r") do h
        (; S = read(h["S_pos"]), Sw = read(h["S_w"]), alm = read(h["alm"]), xc = read(h["xc"]), N_com = read(h["N_com"]), Rv = read(h["R_valid"]),
           a = read(h["a"]), R_S = read_attribute(h, "R_S"), R_N = read_attribute(h, "R_N"), t = read_attribute(h, "t"), N_pos_out = read(h["N_pos_out"]), path)
    end
end
function oracle_pre!(zr, a, od)
    k = argmin(abs.(od.a .- a)); abs(od.a[k] - a) <= 1e-12 * a || error("oracle: no data at a = $a")
    sim = zr.sim; h = sim.h; N = sim.N[1]
    xc = od.xc[:, k]
    zr.a_cur = a; zr.xc = xc; zr.pf = zeros(3); zr.gff = zeros(3)
    sim.origin = ntuple(c -> round(Int, xc[c] / h - (N - 1) / 2) * h, 3)
    nS = size(od.S, 2); xS = Matrix{Float64}(undef, 3, nS)
    @inbounds for j in 1:nS, c in 1:3
        xS[c, j] = xc[c] + minimg1(od.S[c, j, k] - xc[c])
    end
    zr.xS = xS; zr.VS = od.Sw .* h^3
    zr.alm = od.alm[1:(zr.lmax_far+1)^2, k]
    if zr.ns_images
        xN = sim.x .- xc
        rN = maximum(sqrt(xN[1, j]^2 + xN[2, j]^2 + xN[3, j]^2) for j in 1:size(xN, 2))
        rel = hcat(xN, zr.xS .- xc); wts = vcat(ones(size(xN, 2)), zr.VS ./ h^3)
        a_ns = ZL._ns_images(zr, rel, wts, xc, rN + h)
        zr.diag[:a_ns] = a_ns; zr.alm = zr.alm .+ a_ns
    end
    zr.diag[:k] = k
    return nothing
end

function mesh_size(rmaxS)
    return 2 * ceil(Int, rmaxS / H_MESH) + 14
end

function run_one(name, B, tag, model)
    odir = joinpath(RDIR, SET, model); mkpath(odir)
    out = joinpath(odir, tname(name, B, tag))
    isfile(out) && (say("exists, skipped: $out"); return)
    t_all = time()
    tab = ZL.read_table(joinpath(TDIR, tname(name, B, tag)))
    ic = h5open(joinpath(NDIR, tname(name, B)), "r") do h
        (; x = read(h["x"]), p = read(h["p"]), V = read(h["V"]), ids = Int.(read(h["ids"])))
    end
    od = model in ("oracle", "swapA", "swapB") ? load_oracle(name, B) : nothing
    if od !== nothing
        abs(od.R_S - tab.R_S) < 1e-9 || error("oracle R_S $(od.R_S) != table R_S $(tab.R_S): oracle and table must use the same zone widths")
    end
    # mesh covering zone S over the whole run (+ margin)
    rmaxS = 0.0
    if model in ("lpt", "swapA")
        sh = tab.shell; ftab = ZL.ChebTable(vcat(tab.x_c, tab.dx_c_dD, tab.frame_accel), tab.D[1], tab.D[end]; var = :D); y = zeros(9)
        for D in range(tab.D[1], tab.D[end]; length = 25)
            ZL.eval!(y, ftab, D)
            for j in 1:length(sh.V)
                v = sh.q[:, j]; Dn = 1.0
                for ps in vcat([sh.psi1, sh.psi2], sh.psi_higher); Dn *= D; v = v .+ Dn .* ps[:, j]; end
                rmaxS = max(rmaxS, sqrt(sum(abs2, v .- y[1:3])))
            end
        end
    else
        for k in 1:size(od.S, 3), j in 1:size(od.S, 2)
            rmaxS = max(rmaxS, sqrt(sum(c -> minimg1(od.S[c, j, k] - od.xc[c, k])^2, 1:3)))
        end
    end
    N = mesh_size(rmaxS)
    particles = (x = ic.x, p = ic.p, V = ic.V, a = al[1])
    t_setup = time()
    zr = ZL.ZoomRun(tab, particles; mesh = (N = N, h = H_MESH), Ωm = OMEGA_M, mode = :lpt, kernel = :spectral_matched, box = L_BOX,
                    frame_mode = :parent, ns_images = true, fft_flags = FFTW.ESTIMATE, kernel_Mfac = KMFAC)
    if model == "oracle"
        zr.sim.pre! = (s_, a) -> oracle_pre!(zr, a, od)
    elseif model == "swapA"         # LPT zone S (table shell) + ORACLE (parent) far field: the table alm replaced by the oracle alm; N∪S images kept (computed from LPT S)
        zr.sim.pre! = (s_, a) -> begin
            ZL._prepare!(zr, a)
            k = argmin(abs.(od.a .- a)); abs(od.a[k] - a) <= 1e-12 * a || error("oracle: no data at a = $a")
            zr.alm = od.alm[1:(zr.lmax_far+1)^2, k] .+ zr.diag[:a_ns]
        end
    elseif model == "swapB"         # ORACLE (parent) zone S + LPT-table far field
        zr.sim.pre! = (s_, a) -> begin
            oracle_pre!(zr, a, od)
            D = ZL.growth_at(zr.growth, a)[1]; av = zeros(size(zr.table.alm, 1)); ZL.eval!(av, zr.atab, D)
            zr.alm = av[1:(zr.lmax_far+1)^2] .+ zr.diag[:a_ns]
        end
    end
    t_setup = time() - t_setup
    nN = size(ic.x, 2); h3 = H_MESH^3
    com = zeros(3, nst); rmaxN = zeros(nst); rvS = zeros(nst); rvT = fill(NaN, nst); wall = zeros(nst)
    rvtab = ZL.ChebTable(reshape(tab.R_valid, 1, :), tab.domain[1], tab.domain[2]); yv = zeros(1)
    pos_out = zeros(3, nN, length(OUT_Z)); mom_out = zeros(3, nN, length(OUT_Z))
    function record!(i)
        zr_ = zr; xc = zr_.xc
        com[:, i] = vec(sum(zr_.sim.x; dims = 2)) ./ nN
        rmaxN[i] = sqrt(maximum(sum(abs2, zr_.sim.x .- xc; dims = 1)))
        # R_valid from the S elements that carry F weight (S weight < 0.999): |x_S - x_c| minimum (nearest F element in the shell range)
        m = Inf
        w = zr_.VS ./ h3
        for j in 1:size(zr_.xS, 2)
            w[j] < 0.999 || continue
            m = min(m, sqrt((zr_.xS[1, j] - xc[1])^2 + (zr_.xS[2, j] - xc[2])^2 + (zr_.xS[3, j] - xc[3])^2))
        end
        rvS[i] = m
        if od !== nothing
            rvT[i] = od.Rv[i]
        else
            D = ZL.growth_at(zr_.growth, zr_.a_cur)[1]; ZL.eval!(yv, rvtab, D); rvT[i] = yv[1]
        end
        if haskey(outk, i)
            jo, _ = outk[i]
            pos_out[:, :, jo] = ZL.positions(zr_; wrap = true); mom_out[:, :, jo] = ZL.momenta(zr_)
        end
    end
    ZL.compute_accel!(zr.sim, zr.sim.a)
    record!(1)
    tlast = Ref(time())
    fail_step = 0; fail_msg = ""; last_i = Ref(1)
    try
        ZL.run!(zr, al[2:end]; callback = (z_, i) -> begin
            wall[i+1] = time() - tlast[]; record!(i + 1); tlast[] = time(); last_i[] = i + 1
            (i % 50 == 0) && say(@sprintf("  %s_B%g%s %s step %d/%d  %.2f s/step", name, B, tag, model, i, LIMIT, wall[i+1]))
        end)
    catch err
        # a diverged run (e.g. a particle leaves the open grid because the interior expansion has become invalid) is a RESULT: keep what we have
        fail_step = last_i[] + 1; fail_msg = sprint(showerror, err)
        say(@sprintf("DIVERGED %s_B%g%s %s at step %d (a = %.4f): %s", name, B, tag, model, fail_step - 1, al[min(fail_step, nst)], fail_msg))
    end
    t_run = sum(wall)
    h5open(out * ".tmp", "w") do h
        h["a"] = al; h["z"] = 1 ./ al .- 1; h["com"] = com; h["rmaxN"] = rmaxN; h["Rvalid_shell"] = rvS; h["Rvalid_ref"] = rvT; h["step_seconds"] = wall
        h["pos_out"] = pos_out; h["mom_out"] = mom_out; h["ids"] = Int32.(ic.ids); h["out_z"] = OUT_Z
        h["xc"] = hcat([let y = zeros(9); ZL.eval!(y, ZL.ChebTable(vcat(tab.x_c, tab.dx_c_dD, tab.frame_accel), tab.D[1], tab.D[end]; var = :D), ZL.growth_at(zr.growth, a)[1]); y[1:3] end for a in al]...)
        a_ = attrs(h)
        a_["target"] = name; a_["B"] = B; a_["tag"] = tag; a_["model"] = model; a_["set"] = SET; a_["mesh_N"] = N; a_["kernel_Mfac"] = KMFAC
        a_["R_N"] = tab.R_N; a_["R_S"] = tab.R_S; a_["wall_total_s"] = time() - t_all; a_["wall_setup_s"] = t_setup; a_["wall_run_s"] = t_run
        a_["rmaxS_Lagr_to_Eul"] = rmaxS; a_["table"] = joinpath(TDIR, tname(name, B, tag)); a_["threads"] = Threads.nthreads()
        a_["zoomlpt_src"] = dirname(pathof(ZoomLPT)); a_["nsteps"] = LIMIT; a_["fail_step"] = fail_step; a_["fail_msg"] = fail_msg; a_["last_step_done"] = last_i[] - 1
    end
    mv(out * ".tmp", out; force = true)
    say(@sprintf("%s %s: N=%d mesh, R_S=%.1f, setup %.1f s, run %.1f s (%.2f s/step), total %.1f s; final rmaxN/Rvalid_ref=%.3f%s", basename(out), model, N, tab.R_S, t_setup, t_run, t_run / max(1, last_i[] - 1),
                 time() - t_all, rmaxN[last_i[]] / rvT[last_i[]], fail_step > 0 ? "  [DIVERGED]" : ""))
end

jobs = NamedTuple[]
names = filter(n -> isempty(ONLY) || n in ONLY, ["halo01", "halo02", "halo03", "halo04", "halo05", "halo06", "halo07", "halo08", "halo09", "halo10",
                                                  "rand01", "rand02", "rand03", "rand04", "rand05"])
for n in names, B in (SET == "variants" ? [10.0] : BSEL)
    if SET == "variants"
        startswith(n, "halo") || get(ENV, "T2A_RANDOM", "0") == "1" || continue
        for v in VARS; push!(jobs, (; n, B, tag = "_" * v, model = "lpt")); end
    else
        for m in MODELS; push!(jobs, (; n, B, tag = "", model = m)); end
    end
end
jobs = jobs[[i for i in eachindex(jobs) if (i - 1) % NPROC == RANK]]
say("rank $RANK/$NPROC set=$SET: $(length(jobs)) runs, $(Threads.nthreads()) threads, KMFAC=$KMFAC")

# scheduler: run whichever pending job has its inputs complete (table verified in a tables log; oracle file closed and finalised), wait otherwise
function table_ready(n, B, tag)
    isfile(joinpath(TDIR, tname(n, B, tag))) || return false
    key = tname(n, B, tag) * ":"
    for lf in readdir(joinpath(WH, "logs"); join = true)
        occursin(r"tab_.*\.log$", lf) || continue
        any(l -> occursin(key, l) && occursin("checksum verified", l), eachline(lf)) && return true
    end
    return false
end
function oracle_ready(n, B)
    fn = SET == "auto" ? joinpath(ODIR_A, tname(n, B)) : joinpath(WG, "oracle", tname(n, B))
    isfile(fn) || return false
    try
        h5open(fn, "r") do h; haskey(h, "step_pm_seconds"); end
    catch
        false
    end
end
ready(j) = table_ready(j.n, j.B, j.tag) && (!(j.model in ("oracle", "swapA", "swapB")) || oracle_ready(j.n, j.B)) && !isfile(joinpath(RDIR, SET, j.model, tname(j.n, j.B, j.tag)))
pending = collect(jobs)
get(ENV, "T2A_REVERSE", "0") == "1" && reverse!(pending)
filter!(j -> !isfile(joinpath(RDIR, SET, j.model, tname(j.n, j.B, j.tag))), pending)
while !isempty(pending)
    i = findfirst(ready, pending)
    if i === nothing
        sleep(30); continue
    end
    j = popat!(pending, i)
    try
        run_one(j.n, j.B, j.tag, j.model)
    catch err
        say("FAILED $(j.n) B=$(j.B) $(j.tag) $(j.model): " * sprint(showerror, err, catch_backtrace()))
    end
end
say("DONE")
