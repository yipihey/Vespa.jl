# convert a deepzoom-ics/1 file to /2: julia -t 32 --project=../p10 ics_v1_to_v2.jl in.h5 out.h5
using ZoomLPT, HDF5
const ZL = ZoomLPT
inp, outp = ARGS[1], ARGS[2]
at = h5open(inp, "r") do h; a = HDF5.attributes(h); (; idx2 = Tuple(parse.(Int128, split(read(a["q_ref_idx2"]), ","))), lev = Int(read(a["q_ref_level"])), L = read(a["boxlength"])); end
origin = (; level = at.lev, idx2 = at.idx2, boxlength = at.L)
t0 = time(); ic = ZL.read_deep_zoom_ics(inp); println("read ", time() - t0)
ic2 = (; a_start = ic.a_start, R_T = ic.RT, q_ref = ic.q_c, x_c0 = ic.x_c0, x_c0_rel = ic.x_c0_rel, p_f0 = ic.p_f0, mean_psi = ic.mean_psi, qrel = ic.q, xrel = ic.xrel, prel = ic.prel, V = ic.V, level = ic.level)
t0 = time(); r = ZL.write_deep_zoom_ics(outp, ic2; format = 2, origin); println("write ", time() - t0, " ", r)
