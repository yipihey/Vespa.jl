# PanphasiaCUDAExt — the device side of Panphasia: IEEE round-to-nearest double mul/add/sub that ptxas may NOT contract into fma
# (__nv_dmul_rn / __nv_dadd_rn), so the octree arithmetic and the double-double math give the same bits as on the CPU.
module PanphasiaCUDAExt
using CUDA, Panphasia
CUDA.@device_override @inline Panphasia._m(a::Float64, b::Float64) = ccall("extern __nv_dmul_rn", llvmcall, Cdouble, (Cdouble, Cdouble), a, b)
CUDA.@device_override @inline Panphasia._a(a::Float64, b::Float64) = ccall("extern __nv_dadd_rn", llvmcall, Cdouble, (Cdouble, Cdouble), a, b)
CUDA.@device_override @inline Panphasia._s(a::Float64, b::Float64) = ccall("extern __nv_dsub_rn", llvmcall, Cdouble, (Cdouble, Cdouble), a, b)
Panphasia.pin!(::CUDA.CUDABackend, a::Array) = (CUDA.pin(a); a)
# strided ky-block copies between the (pinned) host spectra (nh, n, n) and device blocks (nh, b, n): one cuMemcpy3D each
function Panphasia._blk_h2d!(::CUDA.CUDABackend, B::CuArray{T,3}, A::Array{T,3}, j0, h) where {T}
    nh, b, n = size(B)
    CUDA.unsafe_copy3d!(pointer(B), CUDA.DeviceMemory, pointer(A), CUDA.HostMemory, nh, b, n;
                        srcPos=(1, j0 + 1, 1), srcPitch=nh * sizeof(T), srcHeight=size(A, 2), dstPitch=nh * sizeof(T), dstHeight=b)
    return B
end
function Panphasia._blk_d2h!(::CUDA.CUDABackend, A::Array{T,3}, B::CuArray{T,3}, j0, h) where {T}
    nh, b, n = size(B)
    CUDA.synchronize()
    CUDA.unsafe_copy3d!(pointer(A), CUDA.HostMemory, pointer(B), CUDA.DeviceMemory, nh, b, n;
                        dstPos=(1, j0 + 1, 1), dstPitch=nh * sizeof(T), dstHeight=size(A, 2), srcPitch=nh * sizeof(T), srcHeight=b)
    return A
end
end
