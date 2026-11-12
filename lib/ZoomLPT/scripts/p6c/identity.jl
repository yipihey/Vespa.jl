# P6c: identity checks at a_start (no stepping).  julia -t 8 --project=lib/ZoomLPT/scripts/p3_blockamr identity.jl <workdir> [dev0]
#  <p'> (mass-weighted, frame momenta) and the mean acceleration on the particles split into self / zone-S shell / hole / far-field l>=1 table / frame force.
using BlockAMR, ZoomLPT, CUDA, HDF5, TOML, Printf, LinearAlgebra, Statistics
const BA = BlockAMR; const ZL = ZoomLPT
wd = ARGS[1]; atime = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : NaN
cfg = TOML.parsefile(joinpath(wd, "run.toml")); be = BA.backend(:cuda)
tab = ZL.read_table(cfg["table"]); ic = ZL.read_deep_zoom_ics(cfg["ics"])
NB = cfg["NB"]; L = cfg["L"]; Ωm = cfg["Omega_m"]; a0 = isnan(atime) ? cfg["a_start"] : atime
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm)
hier = AMRHierarchy(; nbase = (NB, NB, NB), B = 16, backend = :cuda, T = Float16, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = 1, scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB); ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
V = ic.V; s = vec(sqrt.(sum(abs2, ic.q; dims = 1))); zn = s .< cfg["R_N"]; w = V ./ sum(V); wn = V[zn] ./ sum(V[zn])
@printf("particles %d, zone N (s < R_N) %d\n", length(V), count(zn))
# --- IC-level identities (Float64, from the file)
prel = ic.prel; xrel = ic.xrel
@printf("<p_rel> (all)   = %s, (zone N) = %s ;  |p_f0| = %.4e ; |<p_rel>|/|p_f0| = %.2e\n", string(round.(prel * w, sigdigits=3)), string(round.(prel[:, zn] * wn, sigdigits=3)), norm(ic.p_f0), norm(prel * w) / norm(ic.p_f0))
@printf("<x_rel> (all)   = %s, (zone N) = %s  (cell = %.2e)\n", string(round.(xrel * w, sigdigits=3)), string(round.(xrel[:, zn] * wn, sigdigits=3)), 2.0^-16 * 128)
hz = HybridZoom(hier, spec, it; x_rel = ic.xrel, p_rel = ic.prel, V, a0 = a0, mode = :frame, gradient = :native, amr_levels = 0)
D, xcq, pf, gf, dq = BA._frame(spec, a0)
@printf("a0 = %.5f, D = %.5f, frame x_c-q_c = %s, p_f = %s, frame force gf = %s (|gf| = %.4e)\n", a0, D, string(round.(collect(xcq), sigdigits=4)), string(round.(collect(pf), sigdigits=4)), string(round.(collect(gf), sigdigits=4)), norm(collect(gf)))
function meanacc(; ext, hole, shell, frame)
    hz.use_ext = ext; hz.use_hole = hole; hz.use_shell = shell
    BA.hybrid_compute_accel!(hz, a0); CUDA.synchronize()
    A = hcat(Float64.(BA.to_host(hz.ax)), Float64.(BA.to_host(hz.ay)), Float64.(BA.to_host(hz.az)))' .* L     # physical (frame force included)
    frame || (A .-= collect(gf))
    return A * w, A[:, zn] * wn
end
T = Dict{String,Any}()
T["self"] = meanacc(ext = false, hole = false, shell = false, frame = false)
T["shell+self"] = meanacc(ext = false, hole = false, shell = true, frame = false)
T["hole+self"] = meanacc(ext = false, hole = true, shell = false, frame = false)
T["ext+self"] = meanacc(ext = true, hole = false, shell = false, frame = false)
T["total"] = meanacc(ext = true, hole = true, shell = true, frame = true)
println("mean physical acceleration on particles (all | zone N):")
for k in ("self", "shell+self", "hole+self", "ext+self")
    d = k == "self" ? T[k] : (T[k][1] .- T["self"][1], T[k][2] .- T["self"][2])
    @printf("  %-10s %s | %s\n", k == "self" ? "self" : k * "-self", string(round.(d[1], sigdigits=3)), string(round.(d[2], sigdigits=3)))
end
@printf("  frame force  %s\n", string(round.(collect(gf), sigdigits=3)))
@printf("  TOTAL (all)   %s  |.|/|gf| = %.3f ;  zone N %s |.|/|gf| = %.3f\n", string(round.(T["total"][1], sigdigits=3)), norm(T["total"][1]) / norm(collect(gf)), string(round.(T["total"][2], sigdigits=3)), norm(T["total"][2]) / norm(collect(gf)))
# l=1 of the table and the LPT identity: gf = -[D dx_c/dD + a^5 E^2 D'^2/(1.5 Ωm) d2x_c/dD2]
al, xc, d1, d2 = ZL.table_eval(tab, D)
@printf("table l=1 (y,z,x) at D = %.5f: %s ; lattice l=1: %s\n", D, string(round.(al[2:4], sigdigits=4)), tab.alm_lattice === nothing ? "none" : string(round.(tab.alm_lattice[2:4, argmin(abs.(tab.D .- D))], sigdigits=3)))
