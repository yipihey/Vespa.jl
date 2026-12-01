# ic-l29: species kernel tables extended with the run's tf1.bin shape: dm == tf1 (1e-5) over the whole range incl. beyond CLASS' kmax; continuity at kmax for every species
using ZoomLPT, Printf; const SP = ZoomLPT.Species
include(joinpath(@__DIR__, "..", "p13b", "lin13.jl"))
tf1 = ZoomLPT.DeepDisp.read_tf_table(ARGS[1]); u1 = tf1.u0 + tf1.du * (tf1.n - 1); bg, lt = load_lin13(); a0 = 1 / 201
kmaxc = exp(minimum(lt.lnk[x][end] for x in (:c, :b, :m)))
for s in SP.SPECIES
    t = SP.kernel_table(lt, s, a0; u1=max(SP.KERNEL_U1, u1), ref=tf1)
    f(k) = (u = (log(k) - t.u0) / t.du; i = floor(Int, u); w = u - i; exp((1 - w) * t.lt[i+1] + w * t.lt[i+2]))
    g(k) = (u = (log(k) - tf1.u0) / tf1.du; i = floor(Int, u); w = u - i; exp((1 - w) * tf1.lt[i+1] + w * tf1.lt[i+2]))
    jump = f(kmaxc * 1.0001) / f(kmaxc * 0.9999) - 1
    r = s === :dm ? maximum(abs(f(k) / g(k) - 1) for k in exp.(range(log(1e3), log(8e4); length=200))) : NaN
    @printf("%s: jump at kmax %.2e ; dm vs tf1 max rel diff %s ; T(1e4) %.3e T(5e4) %.3e T(8e4) %.3e\n", s, jump, s === :dm ? @sprintf("%.2e", r) : "-", f(1e4), f(5e4), f(8e4))
end
