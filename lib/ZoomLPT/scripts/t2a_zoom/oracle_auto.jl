# WP-H (T2a-auto): copy of WP-G scripts/t2a/oracle_run.jl with the auto zone-S width and current generator + auto_shell_width, mesh_factor 2 as WP-G. Original header: rerun of the parent (deterministic) with ONLINE oracle data for every target and B in {5,10,15}.
# At every step (including the initial state, 201 states) and for every (target, B):
#   S_pos   Float64 parent positions (wrapped [0,L), as in the PM) of the zone-S particles (Lagrangian R_N <= s < R_S + t/2)
#   a_lm    ZoomLPT.far_field_core of the zone-F elements (weights 1 - W_S) at their PARENT positions (minimum image about
#           x_c) with expansion centre x_c(D(a)) = frame_center(ZoomSetup(order 3, k_c, n)), exactly the call made by
#           zoom.jl's `_oracle_far_generator` (dynamic R_proj rule included)
#   N_com   centre of mass of the zone-N parent particles (unwrapped about x_c)
# and at z = 1, 0.5, 0 the zone-N parent positions (unwrapped about x_c(D)) and momenta.
# usage: julia -t 32 --project=<env> oracle_run.jl  [env: T2A_NW=workers (default 12), T2A_NSTEPS=limit (test), T2A_ONLY=halo01,rand02, T2A_OUT=dir]
using ZoomLPT, DiscoDJNative, HDF5, Printf, Random, Dates, SHA, FFTW, LinearAlgebra
include(joinpath(@__DIR__, "common_h.jl")); include(joinpath(@__DIR__, "..", "t2a", "lib.jl")); include(joinpath(@__DIR__, "..", "t2a", "metrics.jl"))
const NW = parse(Int, get(ENV, "T2A_NW", "12"))
const OUTDIR = get(ENV, "T2A_OUT", ODIR_A)
const BSEL = isempty(get(ENV, "T2A_BS", "")) ? BS : parse.(Float64, split(ENV["T2A_BS"], ','))
const LIMIT = parse(Int, get(ENV, "T2A_NSTEPS", string(NSTEPS)))
const ONLY = filter(!isempty, split(get(ENV, "T2A_ONLY", ""), ','))
# process split: this process handles jobs i with (i-1) % NPROC == RANK (jobs = names x BS)
const RANK = parse(Int, get(ENV, "T2A_RANK", "0")); const NPROC = parse(Int, get(ENV, "T2A_NPROC", "1"))
mkpath(OUTDIR)
say(msg) = (println("[", now(), "] ", msg); flush(stdout))

f = load_field()
al = step_list()[1:LIMIT+1]; nst = length(al)
Dlist = [ZL.growth_D(a; Ωm = OMEGA_M) for a in al]
out_steps = Dict(step_of_z(al, z) => (j, z) for (j, z) in enumerate(OUT_Z) if 1 / (1 + z) <= al[end] + 1e-12)
t0 = time(); shf = ZL.lpt_shapes(f; order = 3, k_c = KC, n = NFILT); say(@sprintf("filtered 3LPT shapes %.1f s", time() - t0))

# ---- targets and setups
tg = h5open(joinpath(WG, "targets.h5"), "r")
names = filter(n -> n != "attrs" && (isempty(ONLY) || n in ONLY), sort(collect(keys(tg))))
jobs = NamedTuple[]
for n in names, B in BSEL
    push!(jobs, (; name = n, B = B, q_c = read(tg[n]["q_c"]), R_L = read_attribute(tg[n], "R_L")))
end
jobs = jobs[[i for i in eachindex(jobs) if (i - 1) % NPROC == RANK]]
say("rank $RANK/$NPROC: $(length(jobs)) jobs: " * join(["$(j.name)_B$(Int(j.B))" for j in jobs], " "))
setups = Vector{Any}(undef, length(jobs))
t0 = time()
let nxt = Threads.Atomic{Int}(1)
    ws = [Threads.@spawn begin
              while (i = Threads.atomic_add!(nxt, 1)) <= length(jobs)
                  j = jobs[i]; RN = j.R_L + j.B
                  # T2a-auto: the zone-S width from ZoomLPT.auto_shell_width (identical call to tables_h.jl, hence identical R_S)
                  info = ZL.auto_shell_width(f; q_c = j.q_c, R_N = RN, w0 = W_FROZEN * RN, t = 4 * H_MESH, order = 3, k_c = KC, n = NFILT,
                                             shapes = shf, rho = RHO_AUTO, Drange = (ZL.growth_D(1 / (1 + ZSTART_PM); Ωm = OMEGA_M), 1.0), cap = 0.35)
                  S0 = ZL.ZoomSetup(f; q_c = j.q_c, R_N = RN, R_S = info.R_S, t = 4 * H_MESH, order = 3, k_c = KC, n = NFILT,
                                    l_max = LMAX, shapes = shf, mesh_factor = 2)   # mesh_factor 2 = the WP-G oracle setting (cost: 768^3 meshes are 3.4x dearer per step)
                  # drop the heavy per-element lattice arrays that the oracle does not use (memory); everything
                  # far_field_core / frame_center need is kept
                  z0 = S0.zs
                  zsm = ZL.ZoneSplit(z0.Np, z0.L, z0.h, z0.V, z0.q_c, z0.R_N, z0.R_S, z0.t, zeros(3, 0), zeros(Int, 3, 0), Float64[],
                                     z0.idxN, z0.idxS, z0.wS, z0.idxF, z0.wF)
                  setups[i] = ZL.ZoomSetup((n == :zs ? zsm : getfield(S0, n) for n in fieldnames(ZL.ZoomSetup))...)
              end
          end for _ in 1:min(NW, 8)]
    foreach(wait, ws)
end
say(@sprintf("%d ZoomSetups built in %.1f s", length(jobs), time() - t0))

# ---- output files
files = Vector{HDF5.File}(undef, length(jobs))
prov = Dict("descriptor" => DESCRIPTOR, "k_c" => KC, "filter_n" => NFILT, "order" => 3, "l_max" => LMAX, "t" => 4 * H_MESH, "w_over_RN" => "auto (rho=0.7)", "auto" => 1,
            "R_out" => 0.4 * L_BOX, "t_out" => 0.05 * L_BOX, "mesh_factor" => 2, "assign" => "pcs", "image_correction" => 1,
            "Omega_m" => OMEGA_M, "L" => L_BOX, "N" => NP, "zoomlpt_snapshot" => dirname(pathof(ZoomLPT)),
            "sha_generator" => bytes2hex(open(sha256, joinpath(dirname(pathof(ZoomLPT)), "generator.jl"))), "created" => string(now()))
for (i, j) in enumerate(jobs)
    S = setups[i]; zs = S.zs; nS = length(zs.idxS); nN = length(zs.idxN)
    h = h5open(joinpath(OUTDIR, @sprintf("%s_B%02d.h5", j.name, j.B)), "w"); files[i] = h
    h["a"] = al; h["z"] = 1 ./ al .- 1; h["D"] = Dlist
    h["S_idx"] = Int32.(zs.idxS); h["S_w"] = zs.wS; h["N_idx"] = Int32.(zs.idxN)
    h["q_c"] = j.q_c
    create_dataset(h, "S_pos", Float64, (3, nS, nst); chunk = (3, nS, 1))
    create_dataset(h, "alm", Float64, ((LMAX + 1)^2, nst); chunk = ((LMAX + 1)^2, 1))
    for nm in ("xc", "N_com"); create_dataset(h, nm, Float64, (3, nst); chunk = (3, 1)); end
    for nm in ("R_valid", "R_proj", "R_zero"); create_dataset(h, nm, Float64, (nst,)); end
    create_dataset(h, "N_pos_out", Float64, (3, nN, length(OUT_Z))); create_dataset(h, "N_mom_out", Float64, (3, nN, length(OUT_Z)))
    h["out_z"] = OUT_Z
    a = attrs(h)
    a["target"] = j.name; a["B"] = j.B; a["R_L"] = j.R_L; a["R_N"] = zs.R_N; a["R_S"] = zs.R_S; a["t"] = zs.t; a["R_proj_setup"] = S.R_proj
    a["layout"] = "S_pos[3,nS,step]: Float64 parent positions of lattice sites S_idx (wrapped [0,L)); S_w taper weight W_S (zone-S weight; zone-F weight is 1-W_S); alm[(l_max+1)^2, step] real Racah, index l^2+l+m+1, about xc[:,step]; xc = frame_center(ZoomSetup order 3 filtered); N_com unwrapped about xc; N_pos_out unwrapped about xc(D) at out_z, N_mom_out momenta (pm.jl convention a^3 E dx/da)."
    for (k, v) in prov; a[k] = v; end
end

# ---- the per-step oracle evaluation
function oracle_eval(S, xs, D)
    zs = S.zs; L = S.L
    xc = ZL.frame_center(S, D)[1]
    nF = length(zs.idxF); Xrel = Matrix{Float64}(undef, 3, nF)
    @inbounds for (e, jj) in enumerate(zs.idxF), c in 1:3
        Xrel[c, e] = minimg(xs[c, jj] - xc[c], L)
    end
    hm = L / (S.mesh_factor * S.Np)
    rmin = S.R_out - S.t_out / 2
    @inbounds for e in S.rem_idx
        rmin = min(rmin, sqrt(Xrel[1, e]^2 + Xrel[2, e]^2 + Xrel[3, e]^2))
    end
    Rz = rmin - sqrt(3.0) * (S.assign_order / 2) * hm
    Rp = min(0.5 * (zs.R_S + Rz), Rz - 0.25 * (Rz - zs.R_N))
    S2 = (; zs = zs, L = S.L, Np = S.Np, l_max = S.l_max, R_out = S.R_out, t_out = S.t_out, R_proj = Rp, mesh_factor = S.mesh_factor,
          deconv = S.deconv, assign_order = S.assign_order, image_correction = S.image_correction, image_mesh = S.image_mesh,
          inner_idx = S.inner_idx, inner_w = S.inner_w, rem_idx = S.rem_idx, rem_w = S.rem_w)
    alm, Rv, info = ZL.far_field_core(S2, Xrel, xc)
    return alm, Rv, Rp, info.R_zero, xc
end

function do_step!(k, sim)
    xs, ps = sim.x, sim.p; D = Dlist[k]
    res = Vector{Any}(undef, length(jobs))
    nxt = Threads.Atomic{Int}(1)
    ws = [Threads.@spawn begin
              while (i = Threads.atomic_add!(nxt, 1)) <= length(jobs)
                  S = setups[i]; zs = S.zs
                  alm, Rv, Rp, Rz, xc = oracle_eval(S, xs, D)
                  Sp = xs[:, zs.idxS]
                  Np_ = Matrix{Float64}(undef, 3, length(zs.idxN)); Mp = ps[:, zs.idxN]
                  for (e, jj) in enumerate(zs.idxN), c in 1:3
                      Np_[c, e] = xc[c] + minimg(xs[c, jj] - xc[c], S.L)
                  end
                  res[i] = (; alm, Rv, Rp, Rz, xc, Sp, com = vec(sum(Np_; dims = 2)) ./ size(Np_, 2), Np_, Mp)
              end
          end for _ in 1:NW]
    foreach(wait, ws)
    for i in eachindex(jobs)
        r = res[i]; h = files[i]
        h["S_pos"][:, :, k] = r.Sp; h["alm"][:, k] = r.alm; h["xc"][:, k] = r.xc; h["N_com"][:, k] = r.com
        h["R_valid"][k] = r.Rv; h["R_proj"][k] = r.Rp; h["R_zero"][k] = r.Rz
        if haskey(out_steps, k)
            jo, _ = out_steps[k]
            h["N_pos_out"][:, :, jo] = r.Np_; h["N_mom_out"][:, :, jo] = r.Mp
        end
    end
end

x, p, V = make_ics(f); sim = new_sim(x, p, V); x = p = nothing
ZL.compute_accel!(sim, sim.a)
tpm = zeros(nst); tfar = zeros(nst)
tfar[1] = @elapsed do_step!(1, sim); say(@sprintf("step 0 oracle %.1f s", tfar[1]))
tlast = Ref(time())
ZL.run!(sim, al[2:end]; callback = (s, i) -> begin
    tpm[i+1] = time() - tlast[]
    tfar[i+1] = @elapsed do_step!(i + 1, s)
    say(@sprintf("step %d/%d a=%.5f  PM %.2f s  oracle %.1f s", i, LIMIT, s.a, tpm[i+1], tfar[i+1]))
    tlast[] = time()
end)
for h in files
    h["step_pm_seconds"] = tpm; h["step_oracle_seconds"] = tfar
    close(h)
end
shaf = bytes2hex(sha256(reinterpret(UInt8, vec(sim.x))))
write(joinpath(OUTDIR, "final_x_rank$(RANK).sha256"), shaf * "\n")
ref = joinpath(WG, "parent", "final_x.sha256")
if LIMIT == NSTEPS && isfile(ref)    # bit-identity of the rerun's final state with the parent run
    say("final-state SHA-256 matches parent run: " * string(strip(read(ref, String)) == shaf))
end
say("DONE; total PM $(sum(tpm)) s, oracle $(sum(tfar)) s")
