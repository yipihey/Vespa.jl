# WP-H step 1: REGENERATED LPT tables with the current generator (WP-D far-field fix: mesh_factor 3, smoothed profile, dQ_F; order-2 schema fix).
#   T2A_MODE=frozen   : w = 0.64 R_N (the frozen T2a setup), B in T2A_BS (default 5,10,15), all 15 targets
#   T2A_MODE=auto     : T2a-auto, R_S grown by ZoomLPT.auto_shell_width (rho = 0.7, cap R_S + t/2 <= 0.35 L), starting from w = 0.64 R_N
#   T2A_MODE=variants : frozen width, B = 10 only, order 2 / order 7 / unfiltered order 3 (post hoc diagnostics); halos only unless T2A_RANDOM=1
# Other env: T2A_RANK/T2A_NPROC (job split), T2A_NW (concurrent workers, default 3), T2A_ONLY=halo01,rand02, T2A_BS=10
# Common to all: order 3 (variants as named), k_c = 0.245, n = 6, N_t = 16, D in [D(a_start), 1], l_max = 24, t = 4 h, generator defaults otherwise.
using ZoomLPT, DiscoDJNative, HDF5, Printf, Random, Dates, SHA, FFTW
include(joinpath(@__DIR__, "common_h.jl")); include(joinpath(@__DIR__, "..", "t2a", "lib.jl"))
const MODE = get(ENV, "T2A_MODE", "frozen")
const RANK = parse(Int, get(ENV, "T2A_RANK", "0")); const NPROC = parse(Int, get(ENV, "T2A_NPROC", "1"))
const NW = parse(Int, get(ENV, "T2A_NW", "3"))
const ONLY = filter(!isempty, split(get(ENV, "T2A_ONLY", ""), ','))
const BSEL = isempty(get(ENV, "T2A_BS", "")) ? BS : parse.(Float64, split(ENV["T2A_BS"], ','))
const TDIR = MODE == "auto" ? TDIR_A : TDIR_F
f = load_field()
D0 = ZL.growth_D(1 / (1 + ZSTART_PM); Ωm = OMEGA_M)
variants = MODE == "variants" ? [(; tag = "_o2", order = 2, k_c = KC), (; tag = "_o7", order = 7, k_c = KC), (; tag = "_unf", order = 3, k_c = Inf)] :
                                [(; tag = "", order = 3, k_c = KC)]
tg = h5open(joinpath(WG, "targets.h5"), "r")
names = filter(n -> (isempty(ONLY) || n in ONLY) && (MODE != "variants" || get(ENV, "T2A_RANDOM", "0") == "1" || startswith(n, "halo")), sort(collect(keys(tg))))
jobs = NamedTuple[]
for n in names, B in (MODE == "variants" ? [10.0] : BSEL), v in variants
    push!(jobs, (; name = n, B = B, v = v, q_c = read(tg[n]["q_c"]), R_L = read_attribute(tg[n], "R_L")))
end
jobs = jobs[[i for i in eachindex(jobs) if (i - 1) % NPROC == RANK]]
say("rank $RANK/$NPROC mode=$MODE: $(length(jobs)) tables; D range [$D0, 1]")
shapes = Dict{Tuple{Int,Float64},Any}()
for v in variants
    haskey(shapes, (v.order, v.k_c)) && continue
    isempty(jobs) && continue
    t0 = time(); shapes[(v.order, v.k_c)] = ZL.lpt_shapes(f; order = v.order, k_c = v.k_c, n = NFILT)
    say(@sprintf("shapes order %d k_c %g: %.1f s", v.order, v.k_c, time() - t0))
end
sha_gen = bytes2hex(open(sha256, joinpath(pathof(ZoomLPT) |> dirname, "generator.jl")))
nxt = Threads.Atomic{Int}(1)
ws = [Threads.@spawn begin
          while (i = Threads.atomic_add!(nxt, 1)) <= length(jobs)
              j = jobs[i]; RN = j.R_L + j.B
              path = joinpath(TDIR, tname(j.name, j.B, j.v.tag))
              isfile(path) && (say("exists, skipped: " * basename(path)); continue)
              t0 = time(); sh = shapes[(j.v.order, j.v.k_c)]
              RS = RN + W_FROZEN * RN; info = nothing
              if MODE == "auto"
                  info = ZL.auto_shell_width(f; q_c = j.q_c, R_N = RN, w0 = W_FROZEN * RN, t = 4 * H_MESH, order = j.v.order, k_c = j.v.k_c, n = NFILT,
                                             shapes = sh, rho = RHO_AUTO, Drange = (D0, 1.0), cap = 0.35)
                  RS = info.R_S
                  say(@sprintf("%s B=%g auto: w %.2f -> %.2f (R_S %.2f, R_S+t/2 %.2f <= %.1f), capped=%s, ratio_min %.3f (need >= %.3f)", j.name, j.B,
                               W_FROZEN * RN, info.w, RS, RS + 2 * H_MESH, 0.35 * L_BOX, string(info.capped), info.ratio_min, 1 / RHO_AUTO))
              end
              S = ZL.ZoomSetup(f; q_c = j.q_c, R_N = RN, R_S = RS, t = 4 * H_MESH, order = j.v.order, k_c = j.v.k_c, n = NFILT, l_max = LMAX, shapes = sh)
              prov = Dict("target" => j.name, "B" => j.B, "variant" => isempty(j.v.tag) ? "baseline" : j.v.tag[2:end], "R_L" => j.R_L, "mode" => MODE,
                          "panphasia_descriptor" => DESCRIPTOR, "delta_file" => "delta_L500_N256.h5", "w_over_RN" => (RS - RN) / RN,
                          "zoomlpt_src" => dirname(pathof(ZoomLPT)), "sha_generator" => sha_gen)
              if info !== nothing
                  prov["auto_rho"] = RHO_AUTO; prov["auto_capped"] = Int(info.capped); prov["auto_R_S_uncapped"] = info.R_S_uncapped
                  prov["auto_ratio_min"] = info.ratio_min; prov["auto_cap"] = 0.35; prov["auto_w0_over_RN"] = W_FROZEN
              end
              tab = ZL.generate_table(S; N_t = NT, Drange = (D0, 1.0), Omega_m = OMEGA_M,
                                      cosmology = Dict("sigma_8" => 0.8102, "n_s" => 0.96822, "H0" => 67.742, "Omega_b" => 0.048891054, "transfer" => "CLASS"),
                                      provenance = prov)
              ZL.write_table(path, tab)
              t = ZL.read_table(path)          # verifies the checksum
              ok = size(t.alm) == size(tab.alm) && t.alm == tab.alm && t.x_c == tab.x_c
              say(@sprintf("%s: %.1f s, %.1f MB, R_S %.2f, checksum verified, roundtrip equal=%s", basename(path), time() - t0, filesize(path) / 1e6, RS, string(ok)))
              if info !== nothing
                  open(joinpath(WH, "logs", "auto_widths.csv"), "a") do io
                      @printf io "%s,%g,%.4f,%.4f,%.4f,%.4f,%d,%.4f,%.4f\n" j.name j.B RN W_FROZEN * RN info.w RS Int(info.capped) info.R_S_uncapped info.ratio_min
                  end
              end
          end
      end for _ in 1:NW]
foreach(wait, ws)
say("DONE")
