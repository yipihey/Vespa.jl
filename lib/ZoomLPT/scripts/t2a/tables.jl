# T2a / WP-G step 6: LPT-outside tables for the zooms.  For each target and B in {5,10,15}: generate_table with
# order 3, k_c = 0.245, n = 6, N_t = 16, D in [D(a_start), 1], l_max = 24 and the generator defaults (R_out = 0.4L, t_out = 0.05L,
# mesh_factor 2, PCS, image correction on, t = 4 h_mesh, w = 0.64 R_N).  For B = 10 only, diagnostic variants: order 2,
# order 7 (both filtered as above) and unfiltered (k_c = Inf) order 3.  write_table then read_table (checksum verified).
# usage: julia -t 32 --project=<env> tables.jl   [env: T2A_RANK, T2A_NPROC, T2A_NW (workers, default 3), T2A_ONLY]
using ZoomLPT, DiscoDJNative, HDF5, Printf, Random, Dates, SHA, FFTW
include(joinpath(@__DIR__, "common.jl")); include(joinpath(@__DIR__, "lib.jl"))
const RANK = parse(Int, get(ENV, "T2A_RANK", "0")); const NPROC = parse(Int, get(ENV, "T2A_NPROC", "1"))
const NW = parse(Int, get(ENV, "T2A_NW", "3"))
const ONLY = filter(!isempty, split(get(ENV, "T2A_ONLY", ""), ','))
const TDIR = joinpath(WG, "tables"); mkpath(TDIR)
say(msg) = (println("[", now(), "] ", msg); flush(stdout))
f = load_field()
D0 = ZL.growth_D(1 / (1 + ZSTART_PM); Ωm = OMEGA_M)
variants = [(; tag = "", order = 3, k_c = KC), (; tag = "_o2", order = 2, k_c = KC), (; tag = "_o7", order = 7, k_c = KC), (; tag = "_unf", order = 3, k_c = Inf)]
tg = h5open(joinpath(WG, "targets.h5"), "r")
names = filter(n -> isempty(ONLY) || n in ONLY, sort(collect(keys(tg))))
jobs = NamedTuple[]
for n in names, B in BS, v in variants
    (v.tag != "" && B != 10.0) && continue
    push!(jobs, (; name = n, B = B, v = v, q_c = read(tg[n]["q_c"]), R_L = read_attribute(tg[n], "R_L")))
end
jobs = jobs[[i for i in eachindex(jobs) if (i - 1) % NPROC == RANK]]
say("rank $RANK/$NPROC: $(length(jobs)) tables; D range [$D0, 1]")
shapes = Dict{Tuple{Int,Float64},Any}()
for v in variants
    haskey(shapes, (v.order, v.k_c)) && continue
    if any(j -> j.v.order == v.order && j.v.k_c == v.k_c, jobs)
        t0 = time(); shapes[(v.order, v.k_c)] = ZL.lpt_shapes(f; order = v.order, k_c = v.k_c, n = NFILT)
        say(@sprintf("shapes order %d k_c %g: %.1f s", v.order, v.k_c, time() - t0))
    end
end
nxt = Threads.Atomic{Int}(1)
ws = [Threads.@spawn begin
          while (i = Threads.atomic_add!(nxt, 1)) <= length(jobs)
              j = jobs[i]; RN = j.R_L + j.B
              path = joinpath(TDIR, @sprintf("%s_B%02d%s.h5", j.name, j.B, j.v.tag))
              isfile(path) && (say("exists, skipped: " * basename(path)); continue)
              t0 = time()
              S = ZL.ZoomSetup(f; q_c = j.q_c, R_N = RN, w = 0.64 * RN, t = 4 * H_MESH, order = j.v.order, k_c = j.v.k_c, n = NFILT,
                               l_max = LMAX, shapes = shapes[(j.v.order, j.v.k_c)])
              prov = Dict("target" => j.name, "B" => j.B, "variant" => isempty(j.v.tag) ? "baseline" : j.v.tag[2:end], "R_L" => j.R_L,
                          "panphasia_descriptor" => DESCRIPTOR, "delta_file" => "delta_L500_N256.h5", "w_over_RN" => 0.64,
                          "zoomlpt_snapshot" => "$(WG)/ZoomLPT_snap",
                          "sha_generator" => bytes2hex(open(sha256, joinpath(WG, "ZoomLPT_snap/src/generator.jl"))))
              tab = ZL.generate_table(S; N_t = NT, Drange = (D0, 1.0), Omega_m = OMEGA_M,
                                      cosmology = Dict("sigma_8" => 0.8102, "n_s" => 0.96822, "H0" => 67.742, "Omega_b" => 0.048891054, "transfer" => "CLASS"),
                                      provenance = prov)
              if j.v.order == 2
                  # ZoomTable's _validate (src/schema.jl:102) errors for an EMPTY psi_higher (order-2 table; reported to WP-A).
                  # Workaround without touching src: store a zero psi_3 so the file is valid; the table's lpt_order stays 2.
                  sh0 = tab.shell
                  sh2 = ZL.ShellData(sh0.q, sh0.V, sh0.psi1, sh0.psi2, [zeros(3, length(sh0.V))])
                  tab = ZL.ZoomTable(; (n => (n == :shell ? sh2 : getfield(tab, n)) for n in fieldnames(ZL.ZoomTable))...)
                  tab.provenance["note_order2"] = "psi_3 stored as zeros (ZoomTable validation requires non-empty psi_higher); lpt_order = 2"
              end
              ZL.write_table(path, tab)
              t = ZL.read_table(path)          # verifies the checksum (throws on mismatch)
              ok = size(t.alm) == size(tab.alm) && t.alm == tab.alm && t.x_c == tab.x_c
              say(@sprintf("%s: %.1f s, %.1f MB, checksum verified, roundtrip equal=%s", basename(path), time() - t0, filesize(path) / 1e6, string(ok)))
          end
      end for _ in 1:NW]
foreach(wait, ws)
say("DONE")
