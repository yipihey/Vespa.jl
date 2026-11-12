# Parity reference: the T6 GPU hybrid run (ZoomLPT reference PM, parent-coordinate mode, matched kernel M = 4N, CIC + FD4,
# 200-step list) re-run WITHOUT the N-union-S periodic-image term (ns_images = false): the BlockAMR isolated run has no parent
# box, so the term does not exist there.  Same table, same ICs, same steps as scripts/t6/run_hybrid.jl otherwise.
#   P3_TARGET=halo01 P3_FAC=2.0 [P3_IMAGES=1 to keep the images]
using CUDA, ZoomLPT, HDF5, Printf, FFTW
include(joinpath(@__DIR__, "..", "t6", "common_n.jl"))
const ZL = ZoomLPT
name = get(ENV, "P3_TARGET", "halo01"); fac = parse(Float64, get(ENV, "P3_FAC", "2.0")); images = get(ENV, "P3_IMAGES", "0") == "1"
const P3 = "/zpool/nvme/data/tabel_scratch/deepzoom/p3"
out = joinpath(P3, @sprintf("ref_%s_%s_%s.h5", name, rtname(fac), images ? "img" : "noimg"))
al = step_list(); nst = length(al)
tab = ZL.read_table(joinpath(TDIR, @sprintf("%s_%s.h5", name, rtname(fac))))
ic = h5open(joinpath(ICDIR, @sprintf("hyb_%s_%s.h5", name, rtname(fac))), "r") do h; (; x = read(h["x"]), p = read(h["p"]), V = read(h["V"])); end
ftab = ZL.ChebTable(vcat(tab.x_c, tab.dx_c_dD, tab.frame_accel), tab.D[1], tab.D[end]; var = :D)
rmaxS = 0.0; sh = tab.shell; y = zeros(9); psis = vcat([sh.psi1, sh.psi2], sh.psi_higher)
for D in range(tab.D[1], tab.D[end]; length = 25)
    ZL.eval!(y, ftab, D); v = copy(sh.q); Dn = 1.0
    for ps in psis; Dn *= D; v .+= Dn .* ps; end
    global rmaxS = max(rmaxS, sqrt(maximum(sum(abs2, v .- y[1:3]; dims = 1))))
end
N = 2 * ceil(Int, rmaxS / H_MESH) + 14
zr = ZL.ZoomRun(tab, (x = ic.x, p = ic.p, V = ic.V, a = al[1]); mesh = (N = N, h = H_MESH), Ωm = OMEGA_M, mode = :lpt, kernel = :spectral_matched,
                box = L_BOX, frame_mode = :parent, ns_images = images, fft_flags = FFTW.ESTIMATE, kernel_Mfac = 4)
gz = ZL.gpu_zoom(zr)
outk = Dict{Int,Int}()
for (j, z) in enumerate(OUT_Z); i = argmin(abs.(al .- 1 / (1 + z))); outk[i] = j; end
pos = zeros(3, size(ic.x, 2), 3); mom = similar(pos); xcs = zeros(3, nst)
CUDA.@sync ZL.gpu_compute_accel!(gz, al[1]); xcs[:, 1] = gz.xc
t0 = time()
ZL.gpu_run!(gz, al[2:end]; callback = (g, i) -> begin
    xcs[:, i+1] = g.xc
    if haskey(outk, i + 1); pos[:, :, outk[i+1]] = ZL.gpu_positions(g; wrap = false); mom[:, :, outk[i+1]] = ZL.gpu_momenta(g); end
end)
@printf("ref %s: N=%d, %d particles, run %.1f s\n", name, N, size(ic.x, 2), time() - t0)
h5open(out, "w") do h
    h["pos_out"] = pos; h["mom_out"] = mom; h["xc"] = xcs; h["a"] = al; h["V"] = ic.V
    a_ = HDF5.attributes(h); a_["N"] = N; a_["images"] = images ? 1 : 0
end
println("wrote ", out)
