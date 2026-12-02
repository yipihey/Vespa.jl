# R7 gate: end-to-end psi2 (and psi1, T) of the block-local recursion vs the DeepDisp chain, real spliced hierarchy.
#   psi1, T: as recursive_psi.jl;  psi2_l(R) = I8[ b (x) psi2_{l-1} ](R) + Poisson[ (1-b) S_l w ](R),  S_l = 3/2-dealiased (tr T)^2 - tr T^2 of the LOCAL T_l on R +- H2 (cubic box <= lattice).
# usage: julia -t 16 --project=../p10 recursive_psi2.jl <meta dir> <dd_chain dir> <l0> [B] [S] [h] [H2] ; env TDIR = dir with T<l0>.jls (dd_chain_T.jl)
include(joinpath(@__DIR__, "recursive_psi.jl"))
TDIR = get(ENV, "TDIR", ""); H2 = length(ARGS) >= 7 ? parse(Int, ARGS[7]) : 24; Sv = length(ARGS) >= 5 ? parse(Int, split(ARGS[5], ",")[1]) : 48
LPD = get(ENV, "LPD", "0") == "1"
TB = deserialize(joinpath(TDIR, @sprintf("T%02d.jls", l0)))
TIJ = ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))
function hp_multi(Rb, dx, km, kinds)        # returns Dict kind -> comps ((x,y,z) order for :psi; T: 6 comps 11 22 33 12 13 23)
    n = size(Rb, 1); mm = mode(n); k1 = 2π .* mm ./ (n * dx); fn = (2π)^1.5 / ((n * dx)^1.5 * n^1.5); X = fft(Rb)
    outs = Dict(k => [similar(X) for _ in 1:(k == :T ? 6 : 3)] for k in kinds)
    Threads.@threads for c in 1:n; for b in 1:n, a in 1:n
        kz, ky, kx = k1[a], k1[b], k1[c]; kq2 = kz^2 + ky^2 + kx^2
        if kq2 == 0; for k in kinds, o in outs[k]; o[a, b, c] = 0; end; continue; end
        kq = sqrt(kq2); w = X[a, b, c] * Tk(kq) * fn * (1 - meyer(kz, km) * meyer(ky, km) * meyer(kx, km)); kv = (kx, ky, kz); mv = (mm[c], mm[b], mm[a])
        for k in kinds
            if k == :psi; for d in 1:3; outs[k][d][a, b, c] = abs(mv[d]) == n ÷ 2 ? 0.0im : im * kv[d] / kq2 * w; end
            else; for (q, (i, j)) in enumerate(TIJ); outs[k][q][a, b, c] = kv[i] * kv[j] / kq2 * w; end; end
        end
    end; end
    Dict(k => [real(bfft(o)) for o in v] for (k, v) in outs)
end
function base_fields(l, lo, hi, kind)
    n = hi .- lo .+ 1; ix = ntuple(a -> lo[a] - pabs(l)[a] + 1, 3)
    sl(A) = A[ix[3]:ix[3]+n[3]-1, ix[2]:ix[2]+n[2]-1, ix[1]:ix[1]+n[1]-1]
    if kind == :psi; return [sl(a) for a in ddabs(l)]
    elseif kind == :psi2; d = DDL[l]; return [sl(Float64.(permutedims(d.psi2[:, :, :, c] .+ Float32(d.V2[c]), (3, 2, 1)))) for c in 1:3]
    else; return [sl(Float64.(permutedims(TB.T[:, :, :, q], (3, 2, 1)))) for q in 1:6]; end
end
function lowpass_interp(ps, l, lo, n, S)       # parent comps on [plo,phi] -> b-filtered, interpolated to the fine region
    ker = kern1(l, S); plo = ntuple(a -> fld(lo[a], 2) - 3 - S, 3)
    [interp8(conv1(conv1(conv1(a, 1, ker), 2, ker), 3, ker), ntuple(a -> plo[a] + S, 3), lo, n) for a in ps]
end
function fields_region(l, lo, hi, S, kinds)       # kinds ⊂ (:psi, :T)
    n = hi .- lo .+ 1
    l == l0 && return Dict(k => base_fields(l, lo, hi, k) for k in kinds)
    plo = ntuple(a -> fld(lo[a], 2) - 3 - S, 3); phi = ntuple(a -> fld(hi[a], 2) + 4 + S, 3); phi = plo .+ maximum(phi .- plo)
    pf = fields_region(l - 1, plo, phi, S, kinds)
    nb = maximum(n) + 2hH; nb += mod(-nb, 4); gl = P.level_geom(pm, l); bs = base(l); cen = ntuple(a -> lo[a] - (nb - n[a]) ÷ 2, 3)
    gb = P.LevelGeom(gl.level, gl.level_p, (nb, nb, nb), ntuple(a -> gl.rel[a] + (cen[a] - bs[a]), 3), gl.abs0, gl.per)
    hb = hp_multi(P.level_noise(e, gb), dxl(l), kmaxl(l), kinds); o = ntuple(a -> lo[a] - cen[a], 3)
    Dict(k => [lp .+ h[o[3]+1:o[3]+n[3], o[2]+1:o[2]+n[2], o[1]+1:o[1]+n[1]] for (lp, h) in zip(lowpass_interp(pf[k], l, lo, n, S), hb[k])] for k in kinds)
end
sf(t) = t <= 0 ? 0.0 : exp(-1 / t); stp(t) = (a = sf(1 - t); a / (a + sf(t)))
win3(E) = (w = [(u = abs(i - (E + 1) / 2) / (E / 2); u <= 0.5 ? 1.0 : stp((u - 0.5) / 0.5)) for i in 1:E]; w .* reshape(w, 1, :) .* reshape(w, 1, 1, :))
function bhp(D, dx, km)        # (1-b) on the periodic box of D (n^3)
    n = size(D, 1); mm = mode(n); k1 = 2π .* mm ./ (n * dx); X = fft(D)
    Threads.@threads for c in 1:n; for b in 1:n, a in 1:n; X[a, b, c] *= 1 - meyer(k1[a], km) * meyer(k1[b], km) * meyer(k1[c], km); end; end
    real(ifft(X))
end
function psi2_region(l, lo, hi, S)
    n = hi .- lo .+ 1
    l == l0 && return base_fields(l, lo, hi, :psi2)
    plo = ntuple(a -> fld(lo[a], 2) - 3 - S, 3); phi = ntuple(a -> fld(hi[a], 2) + 4 + S, 3); phi = plo .+ maximum(phi .- plo)
    lp = lowpass_interp(psi2_region(l - 1, plo, phi, S), l, lo, n, S)
    elo = lo .- H2; ehi = hi .+ H2; E = n[1] + 2H2
    T6 = fields_region(l, elo, ehi, S, [:T])[:T]; T4 = cat((permutedims(t, (3, 2, 1)) for t in T6)...; dims=4)           # (x,y,z,6)
    Sd = permutedims(DD.S_dealiased(T4), (3, 2, 1)); D = bhp(Sd, dxl(l), kmaxl(l)) .* win3(E)
    if LPD       # the LP difference b (x) (S_l - I S_{l-1}) (mode coupling of the fine band into the parent band), windowed on E
        g = 16; qlo = ntuple(a -> fld(elo[a], 2) - 3 - g, 3); qhi = ntuple(a -> fld(ehi[a], 2) + 4 + g, 3); qhi = qlo .+ maximum(qhi .- qlo)
        Tp = fields_region(l - 1, qlo, qhi, S, [:T])[:T]; Tp4 = cat((permutedims(t, (3, 2, 1)) for t in Tp)...; dims=4)
        Sp = permutedims(DD.S_dealiased(Tp4), (3, 2, 1)); np_ = qhi .- qlo .+ 1; keep = (g+1:np_[3]-g, g+1:np_[2]-g, g+1:np_[1]-g)
        Sp = Sp[keep...]; Ip = interp8(Sp, ntuple(a -> qlo[a] + g, 3), elo, (E, E, E))
        Dw = (Sd .- Ip) .* win3(E); D = D .+ (Dw .- bhp(Dw, dxl(l), kmaxl(l)))
    end
    p = DD.poisson_all(permutedims(D, (3, 2, 1)), dxl(l); pad=0, scale=3 / 14)[1]                                        # (x,y,z,3)
    [lp[d] .+ permutedims(p[:, :, :, d], (3, 2, 1))[H2+1:H2+n[3], H2+1:H2+n[2], H2+1:H2+n[1]] for d in 1:3]
end
ctr = ntuple(a -> pabs(LV)[a] + mt.lev[LV].p_n[a] ÷ 2, 3); lo = ntuple(a -> ctr[a] - B ÷ 2 + rand(-20:20), 3); hi = lo .+ (B - 1)
ix = ntuple(a -> lo[a] - pabs(LV)[a] + 1, 3); dd1 = [a[ix[3]:ix[3]+B-1, ix[2]:ix[2]+B-1, ix[1]:ix[1]+B-1] for a in ddabs(LV)]; dd2 = base_fields(LV, lo, hi, :psi2)
t0 = time(); e1 = fields_region(LV, lo, hi, Sv, [:psi])[:psi]; est2 = psi2_region(LV, lo, hi, Sv)
mrm(x) = x .- mean(x); relf(a, b) = sqrt(sum(nrm(mrm(x) .- mrm(y))^2 for (x, y) in zip(a, b)) / sum(nrm(mrm(y))^2 for y in b))
@printf("L%d -> L%d recursion (base DeepDisp at L%d), B=%d h=%d S=%d H2=%d: psi1 %.3e   psi2 %.3e   (%.0f s; rms psi2 in block %.3e)\n", l0, LV, l0, B, hH, Sv, H2, relf(e1, dd1), relf(est2, dd2), time() - t0, sqrt(sum(nrm(mrm(y))^2 for y in dd2)))
