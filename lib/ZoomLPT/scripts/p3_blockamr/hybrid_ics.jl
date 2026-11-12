# Hybrid initial conditions for BlockAMR zooms (ADR-0008 P3 item 5).
#
# (i)  ZoomLPT parent IC subset + merged 2^3/4^3 shells  — the T6 construction (`scripts/t6/{common_n,build_hybrid}.jl`):
#      `build_t6_hybrid_ics` calls T6's own `build_blocks`/`make_particles` (so the particle set is bit-identical to the T6
#      runs); `read_hybrid_ics` reads a file those scripts wrote.  Output = multi-mass particles (world coordinates, canonical
#      momentum p = a² dx/dt with H0 = 1, volume weights V in (h^-1 Mpc)^3, level 8/7/6 = single/2^3/4^3), which is exactly
#      what `BlockAMR.HybridZoom(...; x, p, V, a0)` takes (V becomes the per-particle code mass V/L^3).
# (ii) MUSIC2 nested output (multi-level grafic/Enzo particles): STUB, see `read_music2_nested_ics` — to be implemented when the
#      `music2-deep` branch (P1) delivers levels > 30 with 64-bit indices.
using HDF5

"Read a hybrid IC file written by `scripts/t6/build_hybrid.jl`."
function read_hybrid_ics(path)
    h5open(path, "r") do h
        a = HDF5.attributes(h)
        (; x = read(h["x"]), p = read(h["p"]), V = read(h["V"]), level = Int.(read(h["level"])), q = read(h["q"]),
           RN = read(a["R_N"]), RT = read(a["R_T"]), a_start = read(a["a_start"]), q_c = read(a["q_c"]), target = read(a["target"]))
    end
end

"""
    build_t6_hybrid_ics(name, fac) -> NamedTuple

Rebuild the merged-level set of T6 for target `name` (halo01..) at R_T = fac·R_N from the parent ICs (CPU, ~2 s).
Requires the T6 common code (included here).
"""
function build_t6_hybrid_ics(name, fac)
    @eval Main include(joinpath($(@__DIR__), "..", "t6", "common_n.jl"))
    M = Main
    x_par, p_par, V_par = h5open(joinpath(M.WJ, "ics", "parent_ics.h5"), "r") do h; (read(h["x"]), read(h["p"]), read(h["V"])); end
    tg = h5open(joinpath(M.WG, "targets.h5"), "r")
    qc = read(tg[name]["q_c"]); RL = read_attribute(tg[name], "R_L"); RN = RL + M.BFINE
    s = M.lattice_s(qc); RT = fac * RN; R2 = RN + 0.5 * (RT - RN)
    blocks, st = M.build_blocks(s, qc, RN, R2, RT)
    part = M.make_particles(blocks, x_par, p_par, V_par, qc)
    return (; x = part.x, p = part.p, V = part.V, level = Int.(part.level), q = part.q, RN, RT, a_start = 1 / 50, q_c = qc, target = name)
end

"STUB — MUSIC2 nested-level particle reader (not implemented in P3)."
read_music2_nested_ics(args...; kw...) = error("read_music2_nested_ics: MUSIC2 nested output is a later stage (P1 music2-deep); use read_hybrid_ics / build_t6_hybrid_ics")
