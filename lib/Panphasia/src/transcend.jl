# transcend.jl — the transcendental functions of PANPHASIA's Box-Muller transform.  MUSIC2-deep's Fortran calls glibc's `log` and `sincos`
# (gfortran merges sin/cos of one argument into sincos; libm.so.6 of glibc 2.28, ifunc-selected FMA variants on this EPYC).  On the CPU we call
# exactly those; on the device (ext/PanphasiaCUDAExt.jl) libdevice's __nv_log / __nv_sincos, whose results differ from glibc's in the last bit for a
# small set of inputs: those are corrected from exception tables (exceptions.jl), so the Gaussians are bit-identical on both backends.
const LIBM = "libm.so.6"
@inline _log(x::Float64) = ccall((:log, LIBM), Float64, (Float64,), x)
@inline function _sincos(x::Float64)
    s = Ref{Float64}(0.0); c = Ref{Float64}(0.0)
    ccall((:sincos, LIBM), Cvoid, (Float64, Ref{Float64}, Ref{Float64}), x, s, c)
    return s[], c[]
end
