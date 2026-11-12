# P6c: evolve the hybrid zoom (topgrid only) and, at chosen steps, split the mean acceleration of the particles into self / shell / hole / ext / frame force.
#   julia -t 8 --project=lib/ZoomLPT/scripts/p3_blockamr decompose.jl <workdir> [nsteps=200] [opts: noext nohole noshell]
using BlockAMR, ZoomLPT, CUDA, HDF5, TOML, Printf, LinearAlgebra, Statistics
const BA = BlockAMR; const ZL = ZoomLPT
wd = ARGS[1]; nst = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 200; opts = ARGS[3:end]
cfg = TOML.parsefile(joinpath(wd, "run.toml")); be = BA.backend(:cuda)
tab = ZL.read_table(cfg["table"]); ic = ZL.read_deep_zoom_ics(cfg["ics"])
NB = cfg["NB"]; L = cfg["L"]; Ωm = cfg["Omega_m"]
alist = [parse(Float64, split(l, ',')[2]) for l in readlines("/zpool/nvme/data/tabel_scratch/zoomlpt/wpL/step_list.csv")[2:end]]
as = vcat(cfg["a_start"], filter(a -> a > cfg["a_start"] * (1 + 1e-9) && a <= cfg["a_end"] * (1 + 1e-9), alist))[1:nst+1]
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm)
amr = "amr1" in opts ? 1 : "amr2" in opts ? 2 : "amr3" in opts ? 3 : 0
hier = AMRHierarchy(; nbase = (NB, NB, NB), B = 16, backend = :cuda, T = Float16, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = max(amr, 1), scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB); ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
V = ic.V; w = V ./ sum(V)
Rref = get(cfg, "R_ref", 0.5 * cfg["R_N"])
fine = findall((ic.level .== maximum(ic.level)) .& (vec(sqrt.(sum(abs2, ic.q; dims = 1))) .< Rref))
pol = amr > 0 ? BlockRefinementPolicy(; dthresh = 3.0, nbuf = 2, every = 4, lmax = amr, dm_criterion = true, must_refine_lmax = amr, must_refine_thr = 0.5) : nothing
hz = HybridZoom(hier, spec, it; x_rel = ic.xrel, p_rel = ic.prel, V, a0 = as[1], mode = :frame, gradient = :native, amr_levels = amr, policy = pol, regrid_every = 4,
                mg = (ncycle = 12, mgeps = 1e-5), fine_idx = amr > 0 ? BA.to_device(be, Int32.(fine), Int32) : nothing)
"noext" in opts && (hz.use_ext = false); "nohole" in opts && (hz.use_hole = false); "noshell" in opts && (hz.use_shell = false)
macc(hz) = (A = hcat(Float64.(BA.to_host(hz.ax)), Float64.(BA.to_host(hz.ay)), Float64.(BA.to_host(hz.az)))' .* L; A * w)
function split_terms(hz)
    a = hz.a; D, xcq, pf, gf, dq = BA._frame(hz.spec, a); gf = collect(Float64.(gf))
    u0 = (hz.use_ext, hz.use_hole, hz.use_shell)
    function m(e, h, s); hz.use_ext = e; hz.use_hole = h; hz.use_shell = s; BA.hybrid_compute_accel!(hz, a); CUDA.synchronize(); macc(hz) .- gf; end
    self = m(false, false, false); sh = m(false, false, true) .- self; ho = m(false, true, false) .- self; ex = m(true, false, false) .- self; tot = m(true, true, true)
    hz.use_ext, hz.use_hole, hz.use_shell = u0; BA.hybrid_compute_accel!(hz, a); CUDA.synchronize()
    return (; self, sh, ho, ex, gf, tot = tot .+ 0)
end
Vp = V; RN = cfg["R_N"]
for i in 2:length(as)
    BA.hybrid_step!(hz, as[i])
    if i - 1 in (1, 2, 3, 4, 5, 6, 7, 8, 16, 64, 200) || i == length(as)
        xr = BA.hybrid_positions_rel(hz; to = :frame); com = vec(xr * w)
        t = split_terms(hz)
        @printf("step %3d z=%6.2f |CoM-xc|/R_N=%.3f | gf %s | self %s sh %s ho %s ext %s | total/|gf| = %.3f\n", i - 1, 1 / as[i] - 1, norm(com) / RN, string(round.(t.gf, sigdigits=3)), string(round.(t.self, sigdigits=2)), string(round.(t.sh, sigdigits=3)),
                string(round.(t.ho, sigdigits=3)), string(round.(t.ex, sigdigits=3)), norm(t.tot) / norm(t.gf))
    end
end
