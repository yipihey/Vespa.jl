# R7 diagnostic: how large is the LP update b (x) (psi2_l - I psi2_{l-1}) inside the DENSE chain (DeepDisp) at each level of the real hierarchy?  (the local scheme drops it; the periodic toy gives 2.5e-4 per level)
include(joinpath(@__DIR__, "recursive_psi.jl"))
function kern_fine(l, S); N = 8192; mm = mode(N); k = 2π .* mm ./ (N * dxl(l)); w = [meyer(x, kmaxl(l)) for x in k]; kr = real(ifft(w)); [kr[mod(j, N)+1] for j in -S:S]; end
d2(l) = (d = DDL[l]; [Float64.(permutedims(d.psi2[:, :, :, c] .+ Float32(d.V2[c]), (3, 2, 1))) for c in 1:3])
d1(l) = ddabs(l)
nrm(x) = sqrt(mean(abs2, x)); mrm(x) = x .- mean(x)
S = 48; Bn = 64; ctr = ntuple(a -> pabs(LV)[a] + mt.lev[LV].p_n[a] ÷ 2, 3)
for l in (l0+1):LV
    A = d2(l); Pn = d2(l - 1); A1 = d1(l); P1 = d1(l - 1)
    cl = ntuple(a -> fld(ctr[a], 2^(LV - l)), 3); lo = ntuple(a -> cl[a] - Bn ÷ 2 - S, 3); n = Bn + 2S; hi = lo .+ (n - 1)
    ix = ntuple(a -> lo[a] - pabs(l)[a] + 1, 3); plo = ntuple(a -> fld(lo[a], 2) - 3, 3); phi = ntuple(a -> fld(hi[a], 2) + 4, 3); ip = ntuple(a -> plo[a] - pabs(l - 1)[a] + 1, 3); npp = phi .- plo .+ 1
    out = String[]
    for (nm, F, Pf) in (("psi2", A, Pn), ("psi1", A1, P1))
        fine = [a[ix[3]:ix[3]+n-1, ix[2]:ix[2]+n-1, ix[1]:ix[1]+n-1] for a in F]
        par = [a[ip[3]:ip[3]+npp[3]-1, ip[2]:ip[2]+npp[2]-1, ip[1]:ip[1]+npp[1]-1] for a in Pf]; clo = plo
        Ip = [interp8(a, clo, lo, (n, n, n)) for a in par]
        D = [fine[d] .- Ip[d] for d in 1:3]; ker = kern_fine(l, S)
        Dlp = [conv1(conv1(conv1(x, 1, ker), 2, ker), 3, ker) for x in D]       # valid region 64^3
        cr = S+1:S+Bn; tot = sqrt(sum(nrm(mrm(f[cr, cr, cr]))^2 for f in fine))
        push!(out, @sprintf("%s: |I parent - level| %.2e, LP part b(x)(level - I parent) %.2e (of rms %s of the level in the block)", nm, sqrt(sum(nrm(mrm(x[cr, cr, cr]))^2 for x in D)) / tot, sqrt(sum(nrm(mrm(x))^2 for x in Dlp)) / tot, @sprintf("%.2e", tot)))
    end
    println("L$(l-1) -> L$l: ", join(out, " | "))
end
