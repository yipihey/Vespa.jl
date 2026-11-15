# P13a peak-patch kernels (included by ZoomLPTCUDAExt).  Per radius: upload the six tidal components (Float32, Q^3), one kernel for the collapse height
# h = l1/g(r2,r3) (analytic 3x3 eigenvalues + bilinear table lookup, Float64 in registers), a variance reduction, one kernel for the 26-neighbour local maxima
# with h >= hthr, then only the candidate list (indices, h, T6) returns to the host.  Device memory: 6 Q^3 + Q^3 (h) + Q^3 B (flags) floats.
const PP = ZL.PeakPatch

function k_pp_h!(H, Txx, Tyy, Tzz, Txy, Txz, Tyz, lg, n)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i > length(H) && return nothing
    @inbounds H[i] = Float32(PP.collapse_h(lg, n, Txx[i], Tyy[i], Tzz[i], Txy[i], Txz[i], Tyz[i]))
    return nothing
end
function k_pp_max!(F, H, Q, hthr)
    ix = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    ix > Q * Q * Q && return nothing
    i = (ix - 1) % Q + 1; j = ((ix - 1) ÷ Q) % Q + 1; k = (ix - 1) ÷ (Q * Q) + 1
    @inbounds begin
        v = H[ix]
        if v >= hthr
            ok = true
            for dk in -1:1, dj in -1:1, di in -1:1
                (di == 0 && dj == 0 && dk == 0) && continue
                ii = mod1(i + di, Q); jj = mod1(j + dj, Q); kk = mod1(k + dk, Q)
                H[ii + Q * (jj - 1) + Q * Q * (kk - 1)] > v && (ok = false)
            end
            F[ix] = ok ? 0x01 : 0x00
        else
            F[ix] = 0x00
        end
    end
    return nothing
end

function PP.collapse_scan_gpu(Ts, tab, hthr)
    Q = size(Ts[1], 1); nn = Q^3
    d = ntuple(c -> CuArray(Ts[c]), 6)
    lg = CuArray(tab.lg)
    H = CUDA.zeros(Float32, nn)
    thr = 256; blk = cld(nn, thr)
    @cuda threads=thr blocks=blk k_pp_h!(H, vec(d[1]), vec(d[2]), vec(d[3]), vec(d[4]), vec(d[5]), vec(d[6]), lg, tab.n)
    tr = d[1] .+ d[2] .+ d[3]
    s2 = Float64(sum(x -> Float64(x)^2, tr))
    CUDA.unsafe_free!(tr)
    F = CUDA.zeros(UInt8, nn)
    @cuda threads=thr blocks=blk k_pp_max!(F, H, Q, Float32(hthr))
    idx = Array(findall(!iszero, F))
    cidx = CuArray(idx)
    hv = Array(H[cidx])
    T6 = Matrix{Float32}(undef, 6, length(idx))
    for c in 1:6; T6[c, :] .= Array(vec(d[c])[cidx]); end
    foreach(CUDA.unsafe_free!, d); CUDA.unsafe_free!(H); CUDA.unsafe_free!(F); CUDA.unsafe_free!(lg)
    return s2, Int.(idx), hv, T6
end
