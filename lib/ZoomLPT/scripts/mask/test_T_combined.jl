using Serialization, Printf, Statistics, ZoomLPT, Panphasia, KernelAbstractions, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const DD = ZoomLPT.DeepDisp; FFTW.set_num_threads(4)
dn, ddir, tdir, l0, lt = ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4]), parse(Int, ARGS[5])
d0 = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l0))); tb = deserialize(joinpath(tdir, @sprintf("T%02d.jls", l0)))
ab(A, V) = [Float64.(permutedims(A[:, :, :, c] .+ Float32(V[c]), (3, 2, 1))) for c in 1:3]
ch = BL.bl_context(dn; l_base=l0, order=2); ch.base[l0] = (; lo=Tuple(Int.(ch.mt.lev[l0].p_abs)), psi=ab(d0.psi, d0.V), psi2=ab(d0.psi2, d0.V2), T=[Float64.(permutedims(tb.T[:, :, :, q], (3, 2, 1))) for q in 1:6])
cd = BL.bl_context(dn; l_base=l0, order=2, dev_w=DD.KAWork(KernelAbstractions.CPU(), Float64)); cd.base[l0] = ch.base[l0]
org = ch.mt.lev[lt].p_abs; n = ch.mt.lev[lt].p_n; lo = ntuple(a -> org[a] + div(n[a], 2) - 32, 3); hi = lo .+ 63
nrm(x) = sqrt(mean(abs2, x)); rel(a, b) = sqrt(sum(nrm(x .- y)^2 for (x, y) in zip(a, b)) / sum(nrm(y)^2 for y in b))
hT = BL.fields_region(ch, lt, lo, hi, [:T])[:T]; hPT = BL.fields_region(ch, lt, lo, hi, [:psi, :T]); hTP = BL.fields_region(ch, lt, lo, hi, [:T, :psi])
dT = [Float64.(Array(a)) for a in BL.dev_fields_region(cd, cd.dev, lt, lo, hi, [:T])[:T]]; dPT = BL.dev_fields_region(cd, cd.dev, lt, lo, hi, [:psi, :T]); dPTT = [Float64.(Array(a)) for a in dPT[:T]]
hp1 = BL.fields_region(ch, lt, lo, hi, [:psi])[:psi]
@printf("host T alone vs host [psi,T]: %.2e ; vs host [T,psi]: %.2e ; device T alone vs host T alone %.2e ; device [psi,T] T vs host T alone %.2e ; device [psi,T] T vs device T alone %.2e\n", rel(hPT[:T], hT), rel(hTP[:T], hT), rel(dT, hT), rel(dPTT, hT), rel(dPTT, dT))
@printf("psi: host [psi,T] vs host psi alone %.2e ; device [psi,T] psi vs host psi %.2e\n", rel(hPT[:psi], hp1), rel([Float64.(Array(a)) for a in dPT[:psi]], hp1))
# the LP part alone (base T interpolated) vs HP part
bT = BL.base_slice(ch, l0, ntuple(a -> fld(lo[a], 2) - 3 - 48, 3), ntuple(a -> fld(lo[a], 2) - 3 - 48, 3) .+ 160, :T); @printf("base T slice sizes %s ; rms T %.3e\n", string(size(bT[1])), sqrt(mean(abs2, bT[1])))
for q in 1:6
    d = dT[q] .- hT[q]; mx = argmax(abs.(d)); @printf("comp %d: rms T %.3e rms diff %.3e (rel %.2e) mean diff %.2e max|diff| %.2e at %s\n", q, nrm(hT[q]), nrm(d), nrm(d) / nrm(hT[q]), mean(d), maximum(abs.(d)), string(Tuple(mx)))
end
# the HP part alone: host hp_multi vs device dev_hp on the same noise block
l = lt; n_ = 64; nb = 128; gl = BL.P.level_geom(ch.pm, l); bs = BL.base_idx(ch, l); cen = ntuple(a -> lo[a] - 32, 3)
gb = BL.P.LevelGeom(gl.level, gl.level_p, (nb, nb, nb), ntuple(a -> gl.rel[a] + (cen[a] - bs[a]), 3), gl.abs0, gl.per)
Rb = BL.P.level_noise(ch.e, gb); hh = BL.hp_multi(ch, Rb, l, [:T])[:T]; dh = BL.dev_hp(cd, cd.dev, Rb, l, [:T])[:T]
@printf("HP part of T only: device vs host rel %.2e (per comp %s)\n", rel([Float64.(Array(a)) for a in dh], hh), string([round(nrm(Float64.(Array(dh[q])) .- hh[q]) / nrm(hh[q]), sigdigits=2) for q in 1:6]))
elo = lo .- 24; ehi = hi .+ 24
hE = BL.fields_region(ch, lt, elo, ehi, [:T])[:T]; dE = [Float64.(Array(a)) for a in BL.dev_fields_region(cd, cd.dev, lt, elo, ehi, [:T])[:T]]
@printf("region E=112^3: device T vs host T per comp %s\n", string([round(nrm(dE[q] .- hE[q]) / nrm(hE[q]), sigdigits=2) for q in 1:6]))
# which Nyquist-plane convention does each side use?  zero the Nyquist-plane contribution on the host (DeepDisp convention) and compare the off-diagonal HP part
n = 128; Xh = BL.fft(Rb); mm = BL.mode(n); dxl_ = BL.dxl(ch, l); km = BL.kmaxl(ch, l)
