# the CPU default path must be bit-identical to the pre-WP-K tables:  julia -t 8 --project=lib/ZoomLPT/test cpu_identity.jl t1 64
using DiscoDJNative, FFTW, Serialization, SHA
include(joinpath(@__DIR__, "common.jl"))
geom = Symbol(ARGS[1]); Np = parse(Int, ARGS[2])
ref = deserialize("/zpool/nvme/data/tabel_scratch/zoomlpt/wpK/cpu_$(geom)_$(Np)_mf3.jls").tab
f, kw = geometry(geom, Np)
tab = ZL.generate_table(f; N_t = 16, kw...)          # default device = :cpu
same(a, b) = a == b
println("alm identical: ", same(tab.alm, ref.alm), "   R_valid: ", same(tab.R_valid, ref.R_valid), "   x_c: ", same(tab.x_c, ref.x_c), "   frame_accel: ", same(tab.frame_accel, ref.frame_accel),
        "   shell: ", same(tab.shell.q, ref.shell.q) && same(tab.shell.psi1, ref.shell.psi1), "   criterion: ", same(tab.criterion, ref.criterion))
println("alm sha256 now: ", bytes2hex(sha256(reinterpret(UInt8, vec(tab.alm)))))
println("alm sha256 ref: ", bytes2hex(sha256(reinterpret(UInt8, vec(ref.alm)))))
