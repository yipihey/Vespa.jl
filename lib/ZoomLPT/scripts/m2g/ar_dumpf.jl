# audit_restrict: dump MUSIC's pre-MG density f (DM delta_matter kernel; after coarsen/cut_patch/normalise = what set_f! receives) per level, Float32,
# for one geometry.  julia --project=../p10 ar_dumpf.jl <noise dir> <out dir>
using Printf, KernelAbstractions, CUDA, FFTW, Panphasia
FFTW.set_num_threads(8)
import ZoomLPT; const DD = ZoomLPT.DeepDisp; const SP = ZoomLPT.Species; const P = Panphasia
noisedir, outdir = ARGS[1], ARGS[2]; mkpath(outdir); be = CUDABackend()
TFFILE = "/zpool/nvme/data/tabel_scratch/music_gpu_port/l27/tf_inside_class.txt"
tf1 = DD.read_tf_table(joinpath(noisedir, "tf1.bin")); tfu1 = tf1.u0 + tf1.du * (tf1.n - 1)
tab = SP.music_file_kernel(TFFILE, :delta_matter; n=1 << 20, u0=SP.KERNEL_U0, u1=max(SP.KERNEL_U1, tfu1))
pm = P.music_meta(noisedir); pe = P.Engine(be)
noise = (l, np) -> (g = P.level_geom(pm, l); P.level_noise(pe, g; Tw=Float64, device_gib=16))
rc = DD.music_conv(noisedir; backend=be, T=Float32, wait=false, noise, dc_fix=false, tabs=[tab])
y = rc.data[1]
for l in sort(collect(keys(y))); A = Float32.(y[l]); open(io -> write(io, A), joinpath(outdir, @sprintf("y_L%02d.f32", l)), "w"); end   # spliced TF-grid fields (before finish)
f = DD.music_conv_finish(rc.meta, rc.data[1])
for l in sort(collect(keys(f)))
    A = Float32.(f[l]); open(io -> write(io, A), joinpath(outdir, @sprintf("f_L%02d.f32", l)), "w")
    @printf("L%02d size %s\n", l, string(size(A)))
end
println("===== DONE =====")
