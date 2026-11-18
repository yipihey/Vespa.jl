# PanphasiaCUDAExt — the device side of Panphasia: IEEE round-to-nearest double mul/add/sub that ptxas may NOT contract into fma
# (__nv_dmul_rn / __nv_dadd_rn), so the octree arithmetic and the double-double math give the same bits as on the CPU.
module PanphasiaCUDAExt
using CUDA, Panphasia
CUDA.@device_override @inline Panphasia._m(a::Float64, b::Float64) = ccall("extern __nv_dmul_rn", llvmcall, Cdouble, (Cdouble, Cdouble), a, b)
CUDA.@device_override @inline Panphasia._a(a::Float64, b::Float64) = ccall("extern __nv_dadd_rn", llvmcall, Cdouble, (Cdouble, Cdouble), a, b)
CUDA.@device_override @inline Panphasia._s(a::Float64, b::Float64) = ccall("extern __nv_dsub_rn", llvmcall, Cdouble, (Cdouble, Cdouble), a, b)
Panphasia.pin!(::CUDA.CUDABackend, a::Array) = (CUDA.pin(a); a)
end
