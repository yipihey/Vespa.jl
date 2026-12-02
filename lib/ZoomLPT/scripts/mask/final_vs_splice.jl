# R7 diagnostic: is the FINAL hierarchy (music_conv + music_conv_finish, what DeepDisp solves) consistent with the splice model the local scheme uses?
#   delta_l^model = I8[ b (x) delta_{l-1}^final ] + (1-b) T conv(noise_l block + halo)   vs   delta_l^final  on a 64^3 block, per level; (delta is linear in the field, so this probes the LP/HP consistency directly)
include(joinpath(@__DIR__, "recursive_psi.jl"))      # (needs ARGS: meta dir, a dd_chain dir (unused files are not read beyond l0..LV), l0)
using ZoomLPT; const ZL = ZoomLPT
noise(l, np) = (g = P.level_geom(pm, l); Tuple(g.n) == Tuple(np) || error("geom $l"); P.level_noise(e, g))
r = ZL.music_conv_fields(dn; backend=KernelAbstractions.CPU(), T=Float64, wait=false, noise, tabs=[DD.read_tf_table(joinpath(dn, "tf1.bin"))], shift=(0, 0, 0)); m_ = r.fields[1]
function hp_delta(Rb, dx, km)
    n = size(Rb, 1); mm = mode(n); k1 = 2π .* mm ./ (n * dx); fn = (2π)^1.5 / ((n * dx)^1.5 * n^1.5); X = fft(Rb)
    Threads.@threads for c in 1:n; for b in 1:n, a in 1:n; kq = sqrt(k1[a]^2 + k1[b]^2 + k1[c]^2); X[a, b, c] = kq == 0 ? 0.0im : X[a, b, c] * Tk(kq) * fn * (1 - meyer(k1[a], km) * meyer(k1[b], km) * meyer(k1[c], km)); end; end
    real(bfft(X))
end
S = 48; Bn = 64; ctr = ntuple(a -> pabs(LV)[a] + mt.lev[LV].p_n[a] ÷ 2, 3)
dfin(l) = (lev = m_.levels[l - m_.levelmin + 1]; permutedims(lev.fields[:delta], (3, 2, 1)))        # (z,y,x); lattice index of element i: p_abs + i - 1 (Poisson grid)
mrm(x) = x .- mean(x)
for l in (l0 + 1):LV
    cl = ntuple(a -> fld(ctr[a], 2^(LV - l)), 3); lo = ntuple(a -> cl[a] - Bn ÷ 2, 3); hi = lo .+ (Bn - 1); n = (Bn, Bn, Bn)
    ix = ntuple(a -> lo[a] - pabs(l)[a] + 1, 3); fin = dfin(l)[ix[3]:ix[3]+Bn-1, ix[2]:ix[2]+Bn-1, ix[1]:ix[1]+Bn-1]
    plo = ntuple(a -> fld(lo[a], 2) - 3 - S, 3); phi = ntuple(a -> fld(hi[a], 2) + 4 + S, 3); ip = ntuple(a -> plo[a] - pabs(l - 1)[a] + 1, 3); npp = phi .- plo .+ 1
    par = dfin(l - 1)[ip[3]:ip[3]+npp[3]-1, ip[2]:ip[2]+npp[2]-1, ip[1]:ip[1]+npp[1]-1]; ker = kern1(l, S)
    lp = interp8(conv1(conv1(conv1(par, 1, ker), 2, ker), 3, ker), ntuple(a -> plo[a] + S, 3), lo, n)
    nb = Bn + 2 * 48; nb += mod(-nb, 4); gl = P.level_geom(pm, l); bs = base(l); c0 = (nb - Bn) ÷ 2; cen = ntuple(a -> lo[a] - c0, 3)
    gb = P.LevelGeom(gl.level, gl.level_p, (nb, nb, nb), ntuple(a -> gl.rel[a] + (cen[a] - bs[a]), 3), gl.abs0, gl.per)
    hb = hp_delta(P.level_noise(e, gb), dxl(l), kmaxl(l))[c0+1:c0+Bn, c0+1:c0+Bn, c0+1:c0+Bn]
    mod_ = lp .+ hb; d = mrm(mod_) .- mrm(fin); smooth = mrm(fin)
    println(@sprintf("L%d: delta_final vs splice model (parent final, local HP): rms diff / rms delta = %.3e ; the difference has mean %.2e, rms %.2e ; low-order part (quadratic fit) fraction %.2e", l, nrm(d) / nrm(smooth), mean(mod_ .- fin), nrm(d), 0.0))
end
