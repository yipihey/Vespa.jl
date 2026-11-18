using CUDA, Panphasia, Printf; const P = Panphasia
function gpu_vals!(lg, sn, cs, s2, c2, z0)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= length(lg)
        u = (Float64(z0 + i - 1) - 0.5) * P.INVMP1
        lg[i] = log(u); a = P.TWOPI_F * u
        s, c = sincos(a); sn[i] = s; cs[i] = c
        s2[i] = sin(a); c2[i] = cos(a)
    end
    return
end
N = 1 << 24
for z0 in (UInt32(1), UInt32(1) << 30, UInt32(2000000000))
    lg = CuArray{Float64}(undef, N); sn = similar(lg); cs = similar(lg); s2 = similar(lg); c2 = similar(lg)
    @cuda threads=256 blocks=cld(N,256) gpu_vals!(lg, sn, cs, s2, c2, z0)
    L = Array(lg); S = Array(sn); C = Array(cs); S2 = Array(s2); C2 = Array(c2)
    nl = Threads.Atomic{Int}(0); ns = Threads.Atomic{Int}(0); nc = Threads.Atomic{Int}(0); nsd = Threads.Atomic{Int}(0); nulp = Threads.Atomic{Int}(0)
    Threads.@threads for i in 1:N
        u = (Float64(z0 + i - 1) - 0.5) * P.INVMP1
        l = P._log(u); s, c = P._sincos(P.TWOPI_F * u)
        l != L[i] && Threads.atomic_add!(nl, 1)
        s != S[i] && Threads.atomic_add!(ns, 1)
        c != C[i] && Threads.atomic_add!(nc, 1)
        (S2[i] != S[i] || C2[i] != C[i]) && Threads.atomic_add!(nsd, 1)
        d = max(abs(reinterpret(Int64, l) - reinterpret(Int64, L[i])), abs(reinterpret(Int64, s) - reinterpret(Int64, S[i])), abs(reinterpret(Int64, c) - reinterpret(Int64, C[i])))
        d > 1 && Threads.atomic_add!(nulp, 1)
    end
    @printf("z0=%d: log %.3e  sin %.3e  cos %.3e  (sincos!=sin/cos %d, >1ulp %d)\n", z0, nl[]/N, ns[]/N, nc[]/N, nsd[], nulp[])
end
