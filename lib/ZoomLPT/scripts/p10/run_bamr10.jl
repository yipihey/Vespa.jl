# P10 step 6 (GPU, adapted from p9/run_bamr.jl): the T4 B1 merged-lattice tier sets in BlockAMR's HybridZoom (isolated topgrid + static tier-following refinement + lattice hole + cube-averaged softening),
# T4 B1_tau0.4 table, WL 200-step list, outputs z = 30, 25, 20 (all particles).   H1 = all singles (control).
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB P10_RF=18 julia -t 8 --project=<snap>/lib/ZoomLPT/scripts/p3_blockamr lib/ZoomLPT/scripts/p9/run_bamr.jl H1 H2 H3 H4
#   env: P10_LATHOLE=0 (analytic hole), P10_TIERREF=0 (fine-tier-only refinement), P10_NDYN (dynamic levels beyond the static ones, default 0), P10_NB (default 32), P10_NAMR (default 3)
using BlockAMR, ZoomLPT, CUDA, HDF5, Printf, LinearAlgebra, Statistics
const BA = BlockAMR; const ZL = ZoomLPT
include(joinpath(@__DIR__, "common_h10.jl"))
const LATHOLE = get(ENV, "P10_LATHOLE", "1") == "1"; const TIERREF = get(ENV, "P10_TIERREF", "1") == "1"
const NDYN = parse(Int, get(ENV, "P10_NDYN", "0"))
const SUF = (get(ENV, "P10_PERDIP", "0") == "1" ? "_pdip" : "") * (get(ENV, "P10_NOAMR", "0") == "1" ? "_noamr" : "") * (get(ENV, "P10_HTOP_EXACT", "0") == "1" ? "_ex" : "") * (get(ENV, "P10_TRIM", "0") == "1" ? "_trim" * get(ENV, "P10_MARG", "") : "") * (HTOP_CELLS != 4.0 ? "_ht$(Int(HTOP_CELLS))" : "") * (get(ENV, "P10_T", "f16") == "f32" ? "_f32" : "") * get(ENV, "P10_TABLE_TAG", "") * (get(ENV, "P10_GRAD", "native") != "native" ? "_" * ENV["P10_GRAD"] : "") * (get(ENV, "P10_B", "16") != "16" ? "_B" * ENV["P10_B"] : "") * (get(ENV, "P10_NBUF", "2") != "2" ? "_nb" * ENV["P10_NBUF"] : "") * (haskey(ENV, "P10_LSTAT") ? "_lstat$(ENV["P10_LSTAT"])" : "") * (LATHOLE ? "" : "_anahole") * (TIERREF ? "" : "_finerefonly") * (NDYN > 0 ? "_dyn$NDYN" : "")
const al = step_list(); const nst = length(al)
const outk = Dict{Int,Int}(); for (j, z) in enumerate(OUT_Z); outk[argmin(abs.(al .- 1 / (1 + z)))] = j; end
be = BA.backend(:cuda)
tab = ZL.read_table(TABLE)

function run_one(name)
    out = joinpath(RDIR, "bamr_$(name)$(SUF).h5"); isfile(out) && (say("exists: $out"); return)
    ic = h5open(joinpath(ICDIR, "tier_$(name).h5"), "r") do h
        (; x = read(h["x"]), p = read(h["p"]), V = read(h["V"]), size = read(h["size"]), lid = Int.(read(h["lid"])), q = read(h["q"]), r_out = read(h["r_out"]), sizes = Int.(read(h["sizes"])))
    end
    n = length(ic.V); qc = tab.q_c
    # DESIGN RULE (found in P9b): h_top = the OUTERMOST tier's block, so the particle set's outer boundary lies on level 0 (the zone-S shell is deposited at topgrid resolution); inner tiers refine one level per halving
    h_top = H_MESH * (get(ENV, "P10_HTOP_EXACT", "0") == "1" ? HTOP_CELLS : max(maximum(ic.sizes), HTOP_CELLS)); nam = round(Int, log2(h_top / H_MESH))      # P10: the H1 control uses the same topgrid (h_top = 4 cells, 2 static levels) as H2/H3
    Rcov = tab.R_S + 0.5 * tab.taper_t + 2h_top
    NB = parse(Int, get(ENV, "P10_NB", string(16 * cld(ceil(Int, 2.4 * Rcov / h_top), 16)))); L = NB * h_top
    mtier = Int8[round(Int, log2(Int(s))) for s in ic.size]
    qrel = [minimg1(ic.q[c, j] - qc[c]) for c in 1:3, j in 1:n]
    srad = vec(sqrt.(sum(abs2, qrel; dims = 1)))
    shell = [min(searchsortedfirst(ic.r_out, s; lt = (a, b) -> a <= b), length(ic.r_out)) for s in srad]          # 1-based radial shell
    rtier = Int8[ic.size[j] > 1 ? mtier[j] : Int8(round(Int, log2(ic.sizes[shell[j]]))) for j in 1:n]       # blocks: own tier; singles (incl. skin): the block size of their shell
    rtier = Int8.(min.(rtier, nam))        # P10 B': tiers coarser than h_top (blocks of 8, 16 cells on a 4-cell topgrid) refine like the h_top tier; their softening comes from the cube-averaged deposit (mtier)
    spec = BA.zoom_spec(be, tab; N = NB, L, Ωm = OMEGA_M)
    ntier = nam + 1
    d_tier = [H_MESH * 2.0^j for j in 0:ntier-1]
    lj = [max(0, ceil(Int, log2(h_top / d) - 1e-9)) for d in d_tier]
    lstat = parse(Int, get(ENV, "P10_LSTAT", string(TIERREF ? maximum(lj) : nam))); lmax = lstat + NDYN
    hier = AMRHierarchy(; nbase = (NB, NB, NB), ng = parse(Int, get(ENV, "P10_NG", get(ENV, "P10_GRAD", "native") == "fd4amr" ? "3" : "2")), B = parse(Int, get(ENV, "P10_B", "16")), backend = :cuda, T = (get(ENV, "P10_T", "f16") == "f32" ? Float32 : Float16), nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = max(lmax, 1), scheme = :ctu, gravity_only = true)
    init_base_level!(hier); build_level_tables!(hier, 0)
    it = BA.isolated_topgrid(be, NB, 1 / NB); ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
    pol = lmax == 0 ? nothing : BlockRefinementPolicy(; dthresh = 3.0, nbuf = parse(Int, get(ENV, "P10_NBUF", "2")), every = 4, lmax, dm_criterion = true, must_refine_lmax = lstat, must_refine_thr = 0.5)
    t0 = time()
    hz = HybridZoom(hier, spec, it; x = ic.x, p = ic.p, V = ic.V, a0 = al[1], mode = :frame, gradient = Symbol(get(ENV, "P10_GRAD", "native")), amr_levels = lmax, policy = pol, regrid_every = 4,
                    mg = (ncycle = 12, mgeps = 1e-5))
    BA.set_tiers!(hz, mtier; block = ic.V .^ (1 / 3), drive = (rtier .== 0) .& (mtier .== 0))
    TIERREF && lmax > 0 && BA.set_tier_refinement!(hz, d_tier; rtier, (get(ENV, "P10_TRIM", "0") == "1" ? (; r_out = ic.r_out, nbuf = parse(Int, get(ENV, "P10_NBUF", "2")), marg_fac = parse(Float64, get(ENV, "P10_MARG", "1"))) : (;))...)
    if !TIERREF   # fine-tier-only static mesh: the P6a path (static_parts = the tier-0 particles at every level)
        BA.get_tiers(hz)
    end
    LATHOLE && BA.set_lattice_hole!(hz, qrel)
    get(ENV, "P10_PERDIP", "0") == "1" && BA.set_periodic_dipole!(hz; L_box = L_BOX, shell = tab.shell, coef = parse(Float64, get(ENV, "P10_PERDIP_COEF", "-0.3333333333333333")))
    lmax > 0 && for _ in 1:lmax+1; BA.tier_regrid!(hz); end        # one regrid refines one level deeper
    BA.hybrid_compute_accel!(hz, al[1]); CUDA.synchronize()
    # identity checks at a_start (Q1/ADR): <p'>/|p_f| (V-weighted mean momentum minus frame momentum) and <g'>/|g_f| (V-weighted mean total acceleration, frame force included)
    let (D_, xcq_, pf_, gf_, dq_) = BA._frame(spec, al[1]), w_ = ic.V ./ sum(ic.V)
        Aall = hcat(Float64.(BA.to_host(hz.ax)), Float64.(BA.to_host(hz.ay)), Float64.(BA.to_host(hz.az)))' .* L
        pmean = ic.p * w_ .- collect(pf_); gmean = Aall * w_
        global ID_PP = norm(pmean) / norm(collect(pf_)); global ID_GG = norm(gmean) / norm(collect(gf_))
        say(@sprintf("  IDENTITY a_start: <p'>/|p_f| = %.3e   <g'>/|g_f| = %.3e   (|p_f| = %.4e, |g_f| = %.4e)", ID_PP, ID_GG, norm(collect(pf_)), norm(collect(gf_))))
    end
    if get(ENV, "P10_DECOMP", "0") == "1"      # P10d: decomposition of the mean acceleration at a_start (P6c method): self / shell / hole / ext / frame
        D_, xcq_, pf_, gf_, dq_ = BA._frame(spec, al[1]); w_ = ic.V ./ sum(ic.V); gfv = collect(gf_)
        function meanacc(; ext, hole, shell, frame)
            hz.use_ext = ext; hz.use_hole = hole; hz.use_shell = shell
            BA.hybrid_compute_accel!(hz, al[1]); CUDA.synchronize()
            A = hcat(Float64.(BA.to_host(hz.ax)), Float64.(BA.to_host(hz.ay)), Float64.(BA.to_host(hz.az)))' .* L
            frame || (A .-= gfv)
            return A * w_
        end
        T = Dict("self" => meanacc(ext = false, hole = false, shell = false, frame = false), "shell" => meanacc(ext = false, hole = false, shell = true, frame = false),
                 "hole" => meanacc(ext = false, hole = true, shell = false, frame = false), "ext" => meanacc(ext = true, hole = false, shell = false, frame = false),
                 "shell+hole" => meanacc(ext = false, hole = true, shell = true, frame = false), "total" => meanacc(ext = true, hole = true, shell = true, frame = true))
        say(@sprintf("DECOMP %s: |g_f| = %.4e, frame force %s", name, norm(gfv), string(round.(gfv, sigdigits = 4))))
        for k in ("self", "shell", "hole", "ext", "shell+hole")
            d = k == "self" ? T[k] : T[k] .- T["self"]
            say(@sprintf("DECOMP   %-10s %s  |.|/|g_f| = %.3e", k, string(round.(d, sigdigits = 4)), norm(d) / norm(gfv)))
        end
        say(@sprintf("DECOMP   TOTAL      %s  |.|/|g_f| = %.3e", string(round.(T["total"], sigdigits = 4)), norm(T["total"]) / norm(gfv)))
        al1 = ZL.table_eval(tab, D_)
        say(@sprintf("DECOMP   table l=1 (y,z,x) %s ; lattice l=1 %s", string(round.(al1[1][2:4], sigdigits = 4)), tab.alm_lattice === nothing ? "none" : string(round.(tab.alm_lattice[2:4, argmin(abs.(tab.D .- D_))], sigdigits = 3))))
        hz.use_ext = true; hz.use_hole = true; hz.use_shell = true
        get(ENV, "P10_DECOMP_ONLY", "0") == "1" && return nothing
    end
    tier_nsoft = BA.get_tiers(hz).nsoft
    live = [length(hier.levels[l+1].live) for l in 0:min(lmax, length(hier.levels) - 1)]
    say(@sprintf("%s%s: %d particles (mass tiers %s, refinement tiers %s), lj = %s, static levels %d, live blocks per level %s, softened %d, setup %.1f s", name, SUF, n,
                 string([count(==(t), mtier) for t in 0:ntier-1]), string([count(==(t), rtier) for t in 0:ntier-1]), string(lj), lstat, string(live), tier_nsoft, time() - t0))
    if TIERREF && lmax > 0 && maximum(rtier) > 0
        v0 = BA.tier_refine_violations(hz)
        say(@sprintf("  IC-time refinement check: tier-j particles in tiles finer than l_j: count %s of %s (frac %s); by-tier x level matrix %s", string(v0.count), string([count(==(t), rtier) for t in 0:ntier-1]), string(round.(v0.frac, digits = 3)), string(v0.by_tier)))
    end
    m0 = sum(Float64, hz.rho) / NB^3
    pos_out = zeros(Float32, 3, n, length(OUT_Z)); viol = Any[]
    wall = zeros(nst); tl = Ref(time()); last_i = Ref(1); fail = ""
    try
        BA.hybrid_run!(hz, al[2:end]; callback = (h, i) -> begin
            wall[i+1] = time() - tl[]; tl[] = time(); last_i[] = i + 1
            if haskey(outk, i + 1)
                pos_out[:, :, outk[i+1]] = Float32.(BA.hybrid_positions(h))
                TIERREF && lmax > 0 && maximum(rtier) > 0 && push!(viol, (OUT_Z[outk[i+1]], BA.tier_refine_violations(h)))
            end
            if get(ENV, "P10_DEBUG", "0") == "1" && i % 4 == 0
                u = hcat([Float64.(BA.to_host(getfield(h.parts, f))) for f in (:px, :py, :pz)]...)'; v = hcat([Float64.(BA.to_host(getfield(h.parts, f))) for f in (:vx, :vy, :vz)]...)'
                r = vec(maximum(abs.(u .- 0.5); dims = 1)) .* L; sp = vec(sqrt.(sum(abs2, v; dims = 1))) .* L
                say(@sprintf("  dbg step %d a=%.5f maxr %.4f medr %.4f max|p| %.3e med|p| %.3e argmax r idx %d tier %d", i, h.a, maximum(r), median(r), maximum(sp), median(sp), argmax(r), mtier[argmax(r)]))
            end
            i % 50 == 0 && say(@sprintf("  %s step %d/%d  %.3f s/step", name, i, nst - 1, wall[i+1]))
        end)
    catch err
        fail = sprint(showerror, err); say("DIVERGED/FAILED $name at step $(last_i[]): $fail")
    end
    CUDA.synchronize()
    m1 = sum(Float64, hz.rho) / NB^3
    h5open(out * ".tmp", "w") do h
        h["pos_out"] = pos_out; h["V"] = ic.V; h["size"] = ic.size; h["lid"] = Int32.(ic.lid); h["step_seconds"] = wall; h["out_z"] = OUT_Z; h["lj"] = lj; h["rtier"] = rtier
        for (z, v) in viol; h[@sprintf("viol_frac_z%.0f", z)] = v.frac; h[@sprintf("viol_count_z%.0f", z)] = v.count; h[@sprintf("viol_by_tier_z%.0f", z)] = v.by_tier; end
        a = attrs(h); a["variant"] = name; a["fail_msg"] = fail; a["fail_step"] = isempty(fail) ? 0 : last_i[]; a["last_step_done"] = last_i[] - 1; a["mass_drift"] = m1 / m0 - 1
        a["wall_run_s"] = sum(wall); a["n_particles"] = n; a["nsoft"] = tier_nsoft; a["lathole"] = LATHOLE ? 1 : 0; a["tierref"] = TIERREF ? 1 : 0; a["NB"] = NB; a["h_top"] = h_top; a["n_amr_static"] = lstat
        a["identity_pp"] = ID_PP; a["identity_gg"] = ID_GG; a["gpu_mem_gib"] = (CUDA.total_memory() - CUDA.free_memory()) / 2^30
    end
    mv(out * ".tmp", out; force = true)
    say(@sprintf("%s: %d steps, %.1f s (%.3f s/step), mass drift %.1e %s", basename(out), last_i[] - 1, sum(wall), sum(wall) / max(1, last_i[] - 1), m1 / m0 - 1, isempty(fail) ? "" : "[FAILED]"))
    for (z, v) in viol; say(@sprintf("  z=%.0f tier-refinement violations (tier-j particles in tiles finer than l_j): count %s frac %s", z, string(v.count), string(round.(v.frac, digits = 4)))); end
    hz = nothing; hier = nothing; GC.gc(); CUDA.reclaim()
end
for nm in ARGS
    try; run_one(nm); catch err; say("FAILED $nm: " * sprint(showerror, err, catch_backtrace())); end
end
say("DONE")
