# Child process of the block-local noise-store build (BL_NOISE_CHILD=1): a fresh process builds the Float32 stores on the device (the in-process build ran out of device memory next to the stage's
# own pool: used 43 GiB at a 756^3 build that needs ~10 GiB in a fresh process), writes raw Float32 (z,y,x) arrays; the parent reads them.
# usage: julia -t 8 --project=<env> bl_store_child.jl <jobs.jls: Vector{Tuple{Int,Panphasia.LevelGeom}}> <outdir>
using Panphasia, KernelAbstractions, CUDA, Serialization, Printf
const P = Panphasia
jobs = deserialize(ARGS[1]); outdir = ARGS[2]
eg = P.Engine(CUDABackend(); bm32=get(ENV, "BL_NOISE_BM32", "1") == "1")
for (lv, gb) in jobs
    GC.gc(); CUDA.reclaim(); t0 = time()
    R = P.level_noise(eg, gb; Ts=Float32, Tw=Float32, device_gib=parse(Float64, get(ENV, "BL_NOISE_GPU_GIB", "8")))
    R = R isa Array ? R : Array(R)
    open(io -> write(io, R), joinpath(outdir, @sprintf("store_L%02d.f32.tmp", lv)), "w"); mv(joinpath(outdir, @sprintf("store_L%02d.f32.tmp", lv)), joinpath(outdir, @sprintf("store_L%02d.f32", lv)); force=true)
    @printf("[BL store child] level %d: %d^3 in %.1f s (%.1f Mcells/s)\n", lv, gb.n[1], time() - t0, gb.n[1]^3 / (time() - t0) / 1e6); flush(stdout)
end
