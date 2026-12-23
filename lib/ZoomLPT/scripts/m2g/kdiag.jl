# velocity calibration K/(a0 c/h/100) of the DM ICs: regression slope of the written v (= vfact grad(u1 + 6/7 u2) + hybrid) on the 1LPT part g = vfact grad u1
# (= (c/h) psi[G_m] by construction of the CLASS velocity columns), x component, interior cubes of level L (margin cells removed).
#   julia -t 16 kdiag.jl <u1 dump (f64 padded)> <v_0_Lxx.f32> <level> <pn nx,ny,nz> <vfact> [margin=48]
using Printf, Mmap
fu, fv, L, pn, vf = ARGS[1], ARGS[2], parse(Int, ARGS[3]), parse.(Int, split(ARGS[4], ",")), parse(Float64, ARGS[5]); mg = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 48
NB = 4; dims = (pn[3] + 2NB, pn[2] + 2NB, pn[1] + 2NB)
U = open(io -> Mmap.mmap(io, Array{Float64,3}, dims), fu); V = open(io -> Mmap.mmap(io, Array{Float32,3}, dims), fv)
hh = 2.0^L / 60.0; sxy = zeros(pn[1]); sxx = zeros(pn[1]); syy = zeros(pn[1])
Threads.@threads for i in 1+mg:pn[1]-mg
    ii = i + NB; a = 0.0; b = 0.0; c = 0.0
    @inbounds for j in 1+mg:pn[2]-mg, k in 1+mg:pn[3]-mg
        kk = k + NB; jj = j + NB
        g = vf * hh * (-U[kk, jj, ii-3] + 9U[kk, jj, ii-2] - 45U[kk, jj, ii-1] + 45U[kk, jj, ii+1] - 9U[kk, jj, ii+2] + U[kk, jj, ii+3])
        v = Float64(V[kk, jj, ii]); a += g * v; b += g * g; c += v * v
    end
    sxy[i] = a; sxx[i] = b; syy[i] = c
end
@printf("K/(a0 cf/100) = v/g regression slope %.6f  (corr %.6f, rms ratio %.6f)\n", sum(sxy) / sum(sxx), sum(sxy) / sqrt(sum(sxx) * sum(syy)), sqrt(sum(syy) / sum(sxx)))
