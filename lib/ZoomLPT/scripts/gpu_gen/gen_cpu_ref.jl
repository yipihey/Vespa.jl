# CPU reference tables for GPU validation.   julia -t 8 --project=lib/ZoomLPT/test gen_cpu_ref.jl <geom> <Np> [mf]
using DiscoDJNative, FFTW, Serialization, SHA
include(joinpath(@__DIR__, "common.jl"))
geom = Symbol(ARGS[1]); Np = parse(Int, ARGS[2]); mf = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 3
out = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpK"
f, kw = geometry(geom, Np)
S = ZL.ZoomSetup(f; kw..., mesh_factor = mf)
t = @elapsed tab = ZL.generate_table(S; N_t = 16)
@printf("CPU generate_table %s Np=%d mf=%d: %.1f s\n", geom, Np, mf, t)
serialize(joinpath(out, "cpu_$(geom)_$(Np)_mf$(mf).jls"), (; tab, time = t))
println("alm sha256: ", bytes2hex(sha256(reinterpret(UInt8, vec(tab.alm)))))
